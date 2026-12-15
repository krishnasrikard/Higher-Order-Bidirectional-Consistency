"""
Reference: https://github.com/zhuyu-cs/MeanFlow/
"""
# Importing Libraries
import numpy as np
import math

import torch
from torch.utils.data import DataLoader
from diffusers.models import AutoencoderKL
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed, DistributedDataParallelKwargs

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
import json
from tqdm.auto import tqdm
import copy, wandb
from copy import deepcopy
import logging
from data.dataset import LMDBLatentsDataset, HFImgLatentDataset
from engines.training.core.initializers import create_loss_fn
from engines.training.core.functions import (
	load_model,
	synchronize_gradients,
	load_sampler,
	array2grid,
	sample_posterior,
	get_lr,
	update_ema,
	create_logger,
	requires_grad
)
from utils.criteria.metrics import InceptionMetrics
from utils.logging import get_logger

# Initializing Logger
logger = get_logger()
logger.setLevel(logging.INFO)


def main(args: dict) -> None:
	# ----------------------------------------------------------------------- #
	# Parameters in config file
	# ----------------------------------------------------------------------- #

	# Basic
	project_name = args.get("project_name")
	method_name = args.get("method_name")
	dataset_name = args.get("dataset_name")
	experiment_name = args.get("experiment_name")

	# Data
	args_data = args.get("data")
	data_dir = args_data.get("data_dir")
	resolution = args_data.get("resolution")

	# Model
	args_model = args.get("model")
	model_name = args_model.get("model_name")
	model_arguments = args_model.get("model_arguments")

	# Sampler
	args_sampler = args.get("sampler")
	sampler_name = args_sampler.get("sampler_name")
	sampler_arguments = args_sampler.get("sampler_arguments")

	# Checkpoints
	args_ckpt = args.get("checkpoints")
	logs_dir = args_ckpt.get("logs_dir")
	report_to = args_ckpt.get("report_to")
	checkpoint_dir = args_ckpt.get("checkpoint_dir")
	checkpointing_steps = args_ckpt.get("checkpointing_steps")
	resume_step = args_ckpt.get("resume_step")
	steps_per_visualization = args_ckpt.get("steps_per_visualization")
	n_samples_for_visualization = args_ckpt.get("n_samples_for_visualization")

	# Optimization
	args_optim = args.get("optimization")
	epochs = args_optim.get("epochs")
	batch_size = args_optim.get("batch_size")
	num_workers = args_optim.get("num_workers")
	max_train_steps = args_optim.get("max_train_steps")
	loss_function_params = args_optim.get("loss_function_params")
	optimizer_params = args_optim.get("optimizer_params")
	warmup_steps = optimizer_params.get("warmup_steps", 0)
	gradient_accumulation_steps = args_optim.get("gradient_accumulation_steps")
	max_grad_norm = args_optim.get("max_grad_norm")
	compile_model = args_optim.get("compile")
	ema_decay = args_optim.get("ema_decay")
	ema_update_freq = args_optim.get("ema_update_freq")
	allow_tf32 = args_optim.get("allow_tf32")
	mixed_precision = args_optim.get("mixed_precision")
	seed = args_optim.get("seed", 0)

	# Distributed Training
	distributed = args.get("distributed", False)
	rank = args.get("rank", 0)
	local_rank = args.get("local_rank", 0)
	world_size = args.get("world_size", 1)
	dist_url = args.get("dist_url", "tcp://127.0.0.1:23456")
	dist_backend = args.get("dist_backend", "nccl")
	
	# ----------------------------------------------------------------------- #
	# Setup Accelerator, Logging, and Reproducibility
	# ----------------------------------------------------------------------- #

	# Updated Paths
	checkpoints_dir = os.path.join(checkpoint_dir, experiment_name)
	wandb_logs_dir = os.path.join(checkpoint_dir, experiment_name, "wandb")
	logs_dir = os.path.join(logs_dir, experiment_name)
	if int(os.environ.get("RANK", 0)) == 0:
		os.makedirs(checkpoints_dir, exist_ok=True)
		os.makedirs(logs_dir, exist_ok=True)
		os.makedirs(wandb_logs_dir, exist_ok=True)

	# Logging Directory and Accelerator Setup
	accelerator_project_config = ProjectConfiguration(
		project_dir=checkpoint_dir, logging_dir=logs_dir
	)

	# Initialize Accelerator
	# DDP copies every buffer from rank 0 at the start of each forward. The losses here
	# run several forwards before one backward, so that in-place copy bumps the version
	# of rope_freqs and the earlier graph fails. Every buffer in these models is a
	# deterministic constant, so there is nothing to sync.
	ddp_kwargs = DistributedDataParallelKwargs(broadcast_buffers=False)

	# When compiling, autocast is applied at the loss call instead. Accelerate patches
	# the model's forward, and an autocast region inside a compiled graph makes
	# inductor emit a backward that silently returns NaN gradients.
	autocast_dtype = {
		"bf16": torch.bfloat16, "fp16": torch.float16
	}.get(mixed_precision) if compile_model else None
	accelerator = Accelerator(
		gradient_accumulation_steps=gradient_accumulation_steps,
		mixed_precision="no" if compile_model else mixed_precision,
		log_with=report_to,
		project_config=accelerator_project_config,
		kwargs_handlers=[ddp_kwargs],
	)
	torch.backends.cudnn.benchmark = True

	# Only the main process operations
	if accelerator.is_main_process:
		# Save training arguments to a JSON file for reproducibility
		json_path = os.path.join(logs_dir, "args.json")
		with open(json_path, 'w') as f:
			json.dump(args, f, indent=4)

		# Logger
		logger.info(f"Experiment directory created at {logs_dir}")

		# Log all args for reference
		logger.info("Training Arguments:")
		for key, value in sorted(args.items()):
			logger.info(f"  {key}: {value}")

	device = accelerator.device

	# Backwards compatibility for MPS (Apple Silicon)
	if torch.backends.mps.is_available():
		accelerator.native_amp = False

	# Set seed for reproducibility
	if seed is not None:
		set_seed(seed + accelerator.process_index)

	# ----------------------------------------------------------------------- #
	# Create Model and Sampler
	# ----------------------------------------------------------------------- #

	# Assertions
	assert resolution % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."

	# Latent Size after VAE encoding
	latent_size = resolution // 8
	in_channels = 4

	# Load Model
	if "in_channels" not in model_arguments:
		model_arguments["in_channels"] = in_channels
	else:
		assert model_arguments["in_channels"] == in_channels, f"Model in_channels must be {in_channels} for the VAE used in this training setup."

	if "latent_size" not in model_arguments:
		model_arguments["latent_size"] = latent_size
	else:
		assert model_arguments["latent_size"] == latent_size, f"Model latent_size must be {latent_size} for the VAE used in this training setup."

	if model_name.__contains__("SiT"):
		if loss_function_params["label_dropout_prob"] > 0:
			assert model_arguments["use_cfg"] == True, "use_cfg must be True when label dropout probability is greater than 0."
		else:
			assert model_arguments["use_cfg"] == False, "use_cfg must be False when label dropout probability is 0."

	model = load_model(
		model_name=model_name,
		model_arguments=model_arguments
	)

	# Load Sampler
	sampler_fn = load_sampler(sampler_name=sampler_name)
	
	model = model.to(device)
	ema = deepcopy(model).to(device)
	requires_grad(ema, False)

	# Create VAE for decoding samples (for visualization)
	vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-mse").to(device)
	vae.eval()

	# Here is a trick from IMM. https://github.com/lumalabs/imm/blob/main/training/encoders.py
	latents_scale = torch.tensor(
		[0.18215, 0.18215, 0.18215, 0.18215]
	).view(1, 4, 1, 1).to(device)
	latents_bias = torch.tensor(
		[0., 0., 0., 0.]
	).view(1, 4, 1, 1).to(device)

	# ----------------------------------------------------------------------- #
	# Create Loss Function, Optimizer, and DataLoader
	# ----------------------------------------------------------------------- #

	# Loss Function
	loss_fn = create_loss_fn(
		loss_function_name=loss_function_params["loss_function_name"],
		loss_arguments=loss_function_params
	).to(device)

	# Logging
	if accelerator.is_main_process:
		print(f"Model Name: {model_name}")
		print(f"Model Arguments: {model_arguments}")
		print(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
		print(f"Sampler Name: {sampler_name}")
		print(f"Sampler Arguments: {sampler_arguments}")
		print(f"Model: {model}")

	# Setup Optimizer
	if allow_tf32:
		torch.backends.cuda.matmul.allow_tf32 = True
		torch.backends.cudnn.allow_tf32 = True
	optimizer = torch.optim.Adam(
		model.parameters(),
		lr=optimizer_params["learning_rate"],
		betas=(optimizer_params["adam_beta1"], optimizer_params["adam_beta2"]),
		weight_decay=optimizer_params["adam_weight_decay"],
		eps=optimizer_params["adam_epsilon"],
	)

	# Setup DataLoader
	train_dataset = HFImgLatentDataset("sdvae-ft-mse-f8d4", data_dir, split="train")
	# Every batch size in configs/ is a power of two, so the process count is held to
	# one as well. That keeps the split exact for any of them.
	assert math.log2(accelerator.num_processes).is_integer(), \
		f"Number of processes {accelerator.num_processes} must be a power of two."

	# The remainder would be dropped silently, so a batch size that does not divide
	# across the processes is rejected rather than floored.
	assert batch_size % accelerator.num_processes == 0, \
		f"batch_size {batch_size} must be divisible by the number of processes "\
		f"{accelerator.num_processes}."
	local_batch_size = batch_size // accelerator.num_processes
	train_dataloader = DataLoader(
		train_dataset,
		batch_size=local_batch_size,
		shuffle=True,
		num_workers=num_workers,
		pin_memory=True,
		drop_last=True
	)
	if accelerator.is_main_process:
		logger.info(f"Dataset contains {len(train_dataset):,} images ({data_dir})")

	# Prepare models for training: Ensure EMA is initialized with synced weights
	update_ema(ema, model, decay=0)

	# Prepare models for training: Set model to train.
	# This enables embedding dropout for classifier-free guidance
	model.train()

	# Prepare models for training: Set EMA model to eval mode
	ema.eval()

	# ----------------------------------------------------------------------- #
	# Training Setup
	# ----------------------------------------------------------------------- #

	# Load checkpoint if resuming training from a specific step.
	global_step = 0
	if resume_step > 0:
		ckpt_name = str(resume_step).zfill(7) +'.pt'
		ckpt = torch.load(
			os.path.join(checkpoints_dir, ckpt_name),
			map_location='cpu',
			weights_only=False,
			)
		model.load_state_dict(ckpt['model'])
		ema.load_state_dict(ckpt['ema'])
		optimizer.load_state_dict(ckpt['opt'])
		global_step = ckpt['steps']
		del ckpt

		# Logging
		if accelerator.is_main_process:
			logger.info(f"Resumed training from checkpoint {ckpt_name} at step {global_step}.")

	# Compile the loss step
	# Compiling the model achieves nothing. torch.func.jvp traces it functionally, so
	# the JVP has to sit inside the compiled region.
	def loss_step_fn(model, images, model_kwargs, global_step):
		return loss_fn(
			model = model,
			images = images,
			model_kwargs = model_kwargs,
			global_step = global_step
		)

	if compile_model:
		torch._dynamo.config.cache_size_limit = 64
		torch._dynamo.config.accumulated_cache_size_limit = 512
		loss_step_fn = torch.compile(
			loss_step_fn, backend="inductor", mode="default"
		)

	# Optimizer Step
	# Not compiled. Tracing Accelerate's optimizer wrapper costs far more than
	# compiling the loss saves.
	def optim_step_fn():
		optimizer.step()
		optimizer.zero_grad(set_to_none=True)

	# Prepare everything with accelerator.
	model, optimizer, train_dataloader = accelerator.prepare(
		model, optimizer, train_dataloader
	)

	# Module the Loss Runs On
	# Compiling the DDP wrapper makes Dynamo split the graph at gradient bucket
	# boundaries, so it is unwrapped and synchronize_gradients reduces by hand.
	loss_model = getattr(model, "module", model) if compile_model else model

	# Calculate total training steps and steps per epoch based on the dataloader and gradient accumulation.
	# NOTE: These calculations should be after accelerator.prepare() to get the correct dataloader length for distributed training.
	steps_per_epoch = len(train_dataloader) // gradient_accumulation_steps
	if max_train_steps is None:
		max_train_steps = epochs * steps_per_epoch
	else:
		logger.info(f"Using specified max_train_steps = {max_train_steps}.")

	# Log training setup summary
	if accelerator.is_main_process:
		logger.info(f"Training setup:")
		logger.info(f"- Epochs: {epochs}")
		logger.info(f"- Batch Size (per process): {local_batch_size}")
		logger.info(f"- Effective Global Batch Size: {local_batch_size * accelerator.num_processes * gradient_accumulation_steps}")
		logger.info(f"- Steps per Epoch: {steps_per_epoch}")
		logger.info(f"- Total Training Steps: {max_train_steps}")

	# Only the main process should log training progress and save checkpoints.
	if accelerator.is_main_process:
		tracker_config = copy.deepcopy(args)
		accelerator.init_trackers(
			project_name="Improved-Mean-Flows-ImageNet256",
			config=tracker_config,
			init_kwargs={
				"wandb": {
					"name": f"{experiment_name}",
					"dir": wandb_logs_dir,
					# "resume": "must",
					# "id": os.environ.get("WANDB_RUN_ID")
				}
			},
		)

	# Set up progress bar: Only show the progress bar once on each machine.
	progress_bar = tqdm(
		range(0, max_train_steps),
		initial=global_step,
		desc="Steps",
		disable=not accelerator.is_local_main_process,
	)

	# ----------------------------------------------------------------------- #
	# Sampling Setup for Visualization During Training
	# ----------------------------------------------------------------------- #

	# Sample a batch of images to visualize the training progress.
	sample_batch_size = n_samples_for_visualization // accelerator.num_processes
	batch = next(iter(train_dataloader))
	gt_xs, _, gt_labels = batch
	gt_xs = gt_xs[:sample_batch_size]
	gt_labels = gt_labels[:sample_batch_size]
	gt_xs = sample_posterior(
		gt_xs.to(device), latents_scale=latents_scale, latents_bias=latents_bias
	)

	# Ground truth labels for sampling
	ys = gt_labels.to(device)

	# Logging Labels
	if accelerator.is_main_process:
		logger.info(f"Labels for sampling during training:")
		print (ys.cpu().numpy(), flush=True)
		print ()

	# Create sampling noise
	n = ys.size(0)
	xT = torch.randn((n, in_channels, latent_size, latent_size), device=device)

	# Initialize Inception metrics (main process only)
	inception_metrics = None
	if accelerator.is_main_process:
		inception_metrics = InceptionMetrics(device=device)

	# ----------------------------------------------------------------------- #
	# Training Loop
	# ----------------------------------------------------------------------- #
	
	logger.info("Starting Training Loop")
	for epoch in range(epochs):
		# Set model to train mode at the start of each epoch.
		model.train()
		for mean_std, _, labels in train_dataloader:
			# Move to Device
			mean_std = mean_std.to(device, non_blocking=True)
			labels = labels.to(device, non_blocking=True)

			# Sample from the mean and std to get the latent vectors
			with torch.no_grad():
				x = sample_posterior(mean_std, latents_scale=latents_scale, latents_bias=latents_bias)

			# Update learning rate with warmup
			current_lr = get_lr(global_step, optimizer_params["learning_rate"], warmup_steps)
			for param_group in optimizer.param_groups:
				param_group['lr'] = current_lr

			# Model Forward
			with accelerator.accumulate(model):
				# Model Arguments
				model_kwargs = dict(y=labels)

				# Forward Pass and Loss Calculation
				# The step is passed as a tensor. torch.compile guards on a
				# Python int by value and would rebuild the graph every step.
				with torch.autocast(
					device.type,
					dtype=autocast_dtype,
					enabled=autocast_dtype is not None,
				):
					loss, metrics = loss_step_fn(
						model = loss_model,
						images = x,
						model_kwargs = model_kwargs,
						global_step = torch.tensor(float(global_step), device=device)
					)
				loss_mean = loss.mean()

				# Optimization
				accelerator.backward(loss_mean)
				grad_norm = torch.tensor(0.0, device=device)
				if accelerator.sync_gradients:
					if compile_model:
						synchronize_gradients(model)
					params_to_clip = model.parameters()
					grad_norm = accelerator.clip_grad_norm_(params_to_clip, max_grad_norm)
				optim_step_fn()

				# EMA Update
				if accelerator.sync_gradients and global_step % ema_update_freq == 0:
					unwrapped_model = getattr(model, "module", model)
					update_ema(
						ema,
						getattr(unwrapped_model, "_orig_mod", unwrapped_model),
						decay=ema_decay
					)

			# Update Progress Bar
			if accelerator.sync_gradients:
				progress_bar.update(1)
				global_step += 1

			# Checkpointing
			if accelerator.sync_gradients:
				if global_step % checkpointing_steps == 0 and global_step > 0 or global_step >= max_train_steps:
					if accelerator.is_main_process:
						unwrapped_model = getattr(model, "module", model)
						original_model = getattr(unwrapped_model, "_orig_mod", unwrapped_model)

						checkpoint = {
							"model": original_model.state_dict(),
							"ema": ema.state_dict(),
							"opt": optimizer.state_dict(),
							"args": args,
							"steps": global_step,
						}
						checkpoint_path = os.path.join(checkpoints_dir, f"{global_step:07d}.pt")
						torch.save(checkpoint, checkpoint_path)
						logger.info(f"Saved checkpoint to {checkpoint_path}")

			# Sampling for Visualization
			if accelerator.sync_gradients:
				if (global_step == 1 or (global_step % steps_per_visualization == 0 and global_step > 0)):
					# The sampler needs the same autocast region as the loss. Accelerate does not
					# patch the forward when compiling, so float32 latents would otherwise reach
					# weights that are already in a lower precision.
					with torch.no_grad(), torch.autocast(
						device.type,
						dtype=autocast_dtype,
						enabled=autocast_dtype is not None,
					):
						# Generate Samples
						samples = sampler_fn(
							model=model,
							latents=xT,
							y=ys,
							**sampler_arguments,
						).to(torch.float32)

						# Decode latent samples to images
						samples = vae.decode(samples / latents_scale + latents_bias).sample
						gt_samples = vae.decode(gt_xs / latents_scale + latents_bias).sample

						# Post-Processing
						samples = (samples + 1) / 2.0
						gt_samples = (gt_samples + 1) / 2.0

					# Gather Samples
					out_samples = accelerator.gather(samples.to(torch.float32))
					gt_samples = accelerator.gather(gt_samples.to(torch.float32))

					# Log samples to W&B
					accelerator.log({
						"Generated Samples": wandb.Image(array2grid(out_samples)),
						"Ground Truth Samples": wandb.Image(array2grid(gt_samples))
					}, step=global_step)

					# Compute and log FID/IS (main process only)
					if accelerator.is_main_process:
						gen_metrics = inception_metrics.compute(gt_samples, out_samples)
						raw_wandb_run = accelerator.get_tracker("wandb", unwrap=True)
						raw_wandb_run.log(gen_metrics, step=global_step)
						logger.info(
							f"Micro FID: {gen_metrics['micro_fid']:.2f}, "
							f"IS: {gen_metrics['inception_score']:.2f}"
						)

					logger.info("Generating samples done.")

				# Log Losses and Gradient Norms
				logs = {
					"loss": accelerator.gather(loss_mean).mean().detach().item(),
					"grad_norm": accelerator.gather(grad_norm).mean().detach().item()
				}
				for metrics_key in metrics.keys():
					logs[metrics_key] = accelerator.gather(metrics[metrics_key]).mean().detach().item()

				# Update progress bar and log to W&B
				progress_bar.set_postfix(**logs)
				if accelerator.is_main_process:
					raw_wandb_run = accelerator.get_tracker("wandb", unwrap=True)
					raw_wandb_run.log(logs)

				# Log to file periodically
				if accelerator.is_main_process and global_step % 100 == 0:
					logs_str = f"Step {global_step}: loss = {logs['loss']:.4f}"
					for metrics_key in metrics.keys():
						logs_str += f", {metrics_key} = {logs[metrics_key]:.4f}"
					logger.info(logs_str)

			# Break
			if global_step >= max_train_steps:
				break

		# Log epoch completion
		if accelerator.is_main_process:
			logger.info(f"Completed Epoch {epoch+1}/{epochs}")

		# End training if max steps reached after epoch completion
		if global_step >= max_train_steps:
			break

	# Wait for all processes to finish training before ending the accelerator.
	accelerator.wait_for_everyone()
	if accelerator.is_main_process:
		logger.info("Training Completed!")
	accelerator.end_training()
