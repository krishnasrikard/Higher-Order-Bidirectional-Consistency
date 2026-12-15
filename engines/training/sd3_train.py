"""
MeanFlow-family fine-tuning of a pretrained Stable Diffusion 3 backbone.

- Follows section 4.3 and Appendix B of the BiFM paper.
- Base weights stay frozen. Only the LoRA adapters and the interval embedding train.
- The optimizer, the EMA, and the checkpoints carry that subset, not the full 2B model.
"""
# Importing Libraries
import numpy as np
import math

import torch
from torch.utils.data import DataLoader
from diffusers import AutoencoderKL
from accelerate import Accelerator
from accelerate.utils import ProjectConfiguration, set_seed
from accelerate.utils import DistributedDataParallelKwargs

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
import json
from tqdm.auto import tqdm
import copy, wandb
from collections import OrderedDict
import logging
from data.dataset import SD3FeatureDataset
from engines.training.core.initializers import create_loss_fn
from engines.training.core.functions import (
	load_model,
	synchronize_gradients,
	load_sampler,
	array2grid,
	get_lr,
	create_logger,
	requires_grad
)
from utils.criteria.clip_similarity import ClipSimilarity
from utils.logging import get_logger

# Initializing Logger
logger = get_logger()
logger.setLevel(logging.INFO)


# ----------------------------------------------------------------------- #
# Helper Functions
# ----------------------------------------------------------------------- #

def trainable_state_dict(model: torch.nn.Module) -> OrderedDict:
	"""
	Collects the parameters that BiFM actually trains.

	Args:
		model (torch.nn.Module): The MF_SD3 model.

	Returns:
		OrderedDict: Detached CPU copies of every trainable parameter.
	"""
	state = OrderedDict()
	for name, param in model.named_parameters():
		if param.requires_grad:
			state[name] = param.detach().cpu().clone()

	return state


def init_trainable_ema(model: torch.nn.Module) -> OrderedDict:
	"""
	Creates the EMA buffer over the trainable parameters.

	- A full deepcopy would hold two billion frozen weights that never change.
	- The EMA only shadows what the optimizer touches.

	Args:
		model (torch.nn.Module): The MF_SD3 model.

	Returns:
		OrderedDict: EMA tensors keyed by parameter name.
	"""
	ema = OrderedDict()
	for name, param in model.named_parameters():
		if param.requires_grad:
			ema[name] = param.detach().clone().float()

	return ema


@torch.no_grad()
def update_trainable_ema(
	ema: OrderedDict, model: torch.nn.Module, decay: float = 0.9999
) -> None:
	"""
	Steps the EMA buffer towards the current trainable parameters.

	Args:
		ema (OrderedDict): EMA tensors keyed by parameter name.
		model (torch.nn.Module): The MF_SD3 model.
		decay (float): EMA decay.
	"""
	for name, param in model.named_parameters():
		if param.requires_grad:
			ema[name].mul_(decay).add_(param.detach().float(), alpha=1 - decay)


# ----------------------------------------------------------------------- #
# Main function
# ----------------------------------------------------------------------- #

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
	max_images = args_data.get("max_images")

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
	wandb_run_id = args_ckpt.get("wandb_run_id")
	steps_per_visualization = args_ckpt.get("steps_per_visualization")
	n_samples_for_visualization = args_ckpt.get("n_samples_for_visualization")

	# Optimization
	args_optim = args.get("optimization")
	epochs = args_optim.get("epochs")
	batch_size = args_optim.get("batch_size")
	num_workers = args_optim.get("num_workers")
	max_train_epochs = args_optim.get("max_train_epochs")
	max_train_steps = args_optim.get("max_train_steps")
	loss_function_params = args_optim.get("loss_function_params")
	optimizer_params = args_optim.get("optimizer_params")
	warmup_steps = optimizer_params.get("warmup_steps", 0)
	lr_decay_start_step = optimizer_params.get("lr_decay_start_step")
	gradient_accumulation_steps = args_optim.get("gradient_accumulation_steps")
	max_grad_norm = args_optim.get("max_grad_norm")
	ema_decay = args_optim.get("ema_decay")
	ema_update_freq = args_optim.get("ema_update_freq")
	allow_tf32 = args_optim.get("allow_tf32")
	mixed_precision = args_optim.get("mixed_precision")
	compile_model = args_optim.get("compile")
	seed = args_optim.get("seed", 0)
	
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
	# DDP copies every buffer from rank 0 at the start of each forward. 
	# The loss runs several forwards before one backward.
	# So that in-place copy bumps buffer versions and the earlier graph fails. 
	# Every buffer here is a deterministic constant.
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

	# Load Model
	model = load_model(
		model_name=model_name,
		model_arguments=model_arguments
	)

	# Load Sampler
	sampler_fn = load_sampler(sampler_name=sampler_name)
	
	model = model.to(device)

	# EMA over the trainable subset only
	ema = init_trainable_ema(model)

	# SD3's VAE, used only to decode the visualization samples
	vae = AutoencoderKL.from_pretrained(
		model_arguments["pretrained_model_name_or_path"], subfolder="vae"
	).to(device)
	vae.eval()
	requires_grad(vae, False)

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
		total_params = sum(p.numel() for p in model.parameters())
		trainable_params = sum(p.numel() for p in model.trainable_parameters())
		print(f"Model Name: {model_name}")
		print(f"Model Arguments: {model_arguments}")
		print(f"Total Parameters: {total_params:,}")
		print(f"Trainable Parameters: {trainable_params:,} ({100.0 * trainable_params / total_params:.2f}%)")
		print(f"Sampler Name: {sampler_name}")
		print(f"Sampler Arguments: {sampler_arguments}")

	# Setup Optimizer over the LoRA adapters and the interval embedding
	if allow_tf32:
		torch.backends.cuda.matmul.allow_tf32 = True
		torch.backends.cudnn.allow_tf32 = True
	optimizer = torch.optim.Adam(
		model.trainable_parameters(),
		lr=optimizer_params["learning_rate"],
		betas=(optimizer_params["adam_beta1"], optimizer_params["adam_beta2"]),
		weight_decay=optimizer_params["adam_weight_decay"],
		eps=optimizer_params["adam_epsilon"],
	)

	# Setup DataLoader
	train_dataset = SD3FeatureDataset(
		data_dir, 
		resolution=resolution,
		split="train", 
		ret_caption=True, 
		max_images=max_images
	)

	# The CFG velocity mixture needs the empty prompt as its unconditional branch. Only
	# the SD3 losses implement this, and it is a no-op when label dropout is zero.
	if hasattr(loss_fn, "set_null_conditioning"):
		loss_fn.set_null_conditioning(
			torch.from_numpy(
				train_dataset.empty_encoder_hidden_states.astype(np.float32)
			).to(device),
			torch.from_numpy(
				train_dataset.empty_pooled_projections.astype(np.float32)
			).to(device),
		)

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

	# Prepare model for training
	model.train()

	# ----------------------------------------------------------------------- #
	# Training Setup
	# ----------------------------------------------------------------------- #

	# Load checkpoint if resuming training from a specific step.
	global_step = 0
	if resume_step > 0:
		ckpt_name = str(resume_step).zfill(7) + '.pt'
		ckpt = torch.load(
			os.path.join(checkpoints_dir, ckpt_name),
			map_location='cpu',
			weights_only=False,
		)
		# Only the trainable subset was saved, so the load is partial by design
		model.load_state_dict(ckpt['model'], strict=False)
		ema = OrderedDict(
			(k, v.to(device).float()) for k, v in ckpt['ema'].items()
		)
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
			model=model,
			images=images,
			model_kwargs=model_kwargs,
			global_step=global_step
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
	assert max_train_steps is None or max_train_epochs is None, \
		"Set max_train_steps or max_train_epochs, not both."
	if max_train_steps is not None:
		logger.info(f"Using specified max_train_steps = {max_train_steps}.")
	elif max_train_epochs is not None:
		max_train_steps = max_train_epochs * steps_per_epoch
		logger.info(f"Stopping at max_train_epochs = {max_train_epochs} of {epochs}.")
	else:
		max_train_steps = epochs * steps_per_epoch

	# Check the LR decay window
	if lr_decay_start_step is not None:
		assert warmup_steps <= lr_decay_start_step < max_train_steps, \
			f"lr_decay_start_step {lr_decay_start_step} not in [warmup, max_train_steps)"

	# Log training setup summary
	if accelerator.is_main_process:
		logger.info(f"Training setup:")
		logger.info(f"- Epochs: {epochs}")
		logger.info(f"- Max Train Epochs: {max_train_epochs}")
		logger.info(f"- Batch Size (per process): {local_batch_size}")
		logger.info(f"- Effective Global Batch Size: {local_batch_size * accelerator.num_processes * gradient_accumulation_steps}")
		logger.info(f"- Steps per Epoch: {steps_per_epoch}")
		logger.info(f"- Total Training Steps: {max_train_steps}")
		logger.info(f"- LR Decay Start Step: {lr_decay_start_step}")

	# Only the main process should log training progress and save checkpoints.
	if accelerator.is_main_process:
		tracker_config = copy.deepcopy(args)

		# Resume into the existing W&B run when the config names one, start a fresh one
		# otherwise. "must" with no id raises, which would break every new run. The
		# WANDB_RUN_ID environment variable is still honoured when the config is silent.
		wandb_kwargs = {"name": f"{experiment_name}", "dir": wandb_logs_dir}
		if wandb_run_id is None:
			wandb_run_id = os.environ.get("WANDB_RUN_ID")
		if wandb_run_id is not None:
			wandb_kwargs["id"] = wandb_run_id
			wandb_kwargs["resume"] = "must"

		accelerator.init_trackers(
			project_name="Improved-Mean-Flows-MagicBrush",
			config=tracker_config,
			init_kwargs={"wandb": wandb_kwargs},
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
	sample_batch_size = max(1, n_samples_for_visualization // accelerator.num_processes)
	batch = next(iter(train_dataloader))
	gt_latents, vis_encoder_hidden_states, vis_pooled_projections, vis_captions = batch
	gt_latents = gt_latents[:sample_batch_size].to(device)
	vis_encoder_hidden_states = vis_encoder_hidden_states[:sample_batch_size].to(device)
	vis_pooled_projections = vis_pooled_projections[:sample_batch_size].to(device)
	vis_captions = list(vis_captions[:sample_batch_size])

	# Null context for guided visualisation
	empty_context = np.load(os.path.join(data_dir, "empty_context.npz"))
	vis_null_encoder_hidden_states = torch.from_numpy(
		empty_context["encoder_hidden_states"].astype(np.float32)
	).to(device).unsqueeze(0).expand_as(vis_encoder_hidden_states).contiguous()
	vis_null_pooled_projections = torch.from_numpy(
		empty_context["pooled_projections"].astype(np.float32)
	).to(device).unsqueeze(0).expand_as(vis_pooled_projections).contiguous()

	# Create sampling noise
	latent_size = resolution // 8
	n = gt_latents.shape[0]
	xT = torch.randn((n, vae.config.latent_channels, latent_size, latent_size), device=device)

	# CLIP scorer for prompt adherence, built once on the main process.
	# FID is not logged here because 16 samples cannot support a 2048 dimensional
	# covariance, whereas a per-sample cosine similarity averages meaningfully.
	clip_scorer = None
	if accelerator.is_main_process:
		clip_scorer = ClipSimilarity(clip_model="ViT-L/14", device=device)

	# Decodes latents back to images in [0, 1]
	@torch.no_grad()
	def decode_latents(latents: torch.Tensor) -> torch.Tensor:
		latents = latents.to(torch.float32) / vae.config.scaling_factor
		latents = latents + vae.config.shift_factor
		images = vae.decode(latents).sample

		return ((images + 1) / 2.0).clamp(0, 1)

	# ----------------------------------------------------------------------- #
	# Training Loop
	# ----------------------------------------------------------------------- #
	
	logger.info("Starting Training Loop")
	for epoch in range(epochs):
		# Set model to train mode at the start of each epoch.
		model.train()
		for latents, encoder_hidden_states, pooled_projections, _ in train_dataloader:
			# Move to Device
			latents = latents.to(device, non_blocking=True)
			encoder_hidden_states = encoder_hidden_states.to(device, non_blocking=True)
			pooled_projections = pooled_projections.to(device, non_blocking=True)

			# Update learning rate with warmup and decay
			current_lr = get_lr(
				global_step, optimizer_params["learning_rate"], warmup_steps,
				lr_decay_start_step, max_train_steps,
			)
			for param_group in optimizer.param_groups:
				param_group['lr'] = current_lr

			# Model Forward
			with accelerator.accumulate(model):
				# Model Arguments
				model_kwargs = dict(
					encoder_hidden_states=encoder_hidden_states,
					pooled_projections=pooled_projections,
				)

				# Forward Pass and Loss Calculation
				# The step is passed as a tensor. torch.compile guards on a
				# Python int by value and would rebuild the graph every step.
				with torch.autocast(
					device.type,
					dtype=autocast_dtype,
					enabled=autocast_dtype is not None,
				):
					loss, metrics = loss_step_fn(
						model=loss_model,
						images=latents,
						model_kwargs=model_kwargs,
						global_step=torch.tensor(float(global_step), device=device)
					)
				loss_mean = loss.mean()

				# Optimization
				accelerator.backward(loss_mean)
				grad_norm = torch.tensor(0.0, device=device)
				if accelerator.sync_gradients:
					if compile_model:
						synchronize_gradients(model)
					params_to_clip = [
						p for p in model.parameters() if p.requires_grad
					]
					grad_norm = accelerator.clip_grad_norm_(params_to_clip, max_grad_norm)
				optim_step_fn()

				# EMA Update
				if accelerator.sync_gradients and global_step % ema_update_freq == 0:
					unwrapped_model = getattr(model, "module", model)
					update_trainable_ema(
						ema,
						unwrapped_model,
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

						# Only the adapters and the interval embedding are saved.
						# The frozen weights come back from the released checkpoint.
						checkpoint = {
							"model": trainable_state_dict(unwrapped_model),
							"ema": OrderedDict(
								(k, v.detach().cpu().clone()) for k, v in ema.items()
							),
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
					model.eval()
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
							encoder_hidden_states=vis_encoder_hidden_states,
							pooled_projections=vis_pooled_projections,
							null_encoder_hidden_states=vis_null_encoder_hidden_states,
							null_pooled_projections=vis_null_pooled_projections,
							**sampler_arguments,
						).to(torch.float32)

						# Decode latent samples to images
						samples = decode_latents(samples)
						gt_samples = decode_latents(gt_latents)
					model.train()

					# Gather Samples
					out_samples = accelerator.gather(samples.to(torch.float32))
					gt_samples = accelerator.gather(gt_samples.to(torch.float32))

					# Log samples to W&B
					accelerator.log({
						"Generated Samples": wandb.Image(array2grid(out_samples)),
						"Ground Truth Samples": wandb.Image(array2grid(gt_samples))
					}, step=global_step)

					# CLIP score against the captions the samples were conditioned on.
					# These are training captions, so this tracks whether text
					# conditioning survives the fine-tune rather than held-out quality.
					if accelerator.is_main_process:
						clip_score = clip_scorer(samples, vis_captions).mean().item()
						raw_wandb_run = accelerator.get_tracker("wandb", unwrap=True)
						raw_wandb_run.log({"clip_score": clip_score}, step=global_step)
						logger.info(f"CLIP Score: {clip_score:.4f}")

					logger.info("Generating samples done.")

				# Log Losses and Gradient Norms
				logs = {
					"loss": accelerator.gather(loss_mean).mean().detach().item(),
					"grad_norm": accelerator.gather(grad_norm).mean().detach().item(),
					"lr": current_lr,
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
