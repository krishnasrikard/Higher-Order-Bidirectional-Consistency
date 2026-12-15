"""
Reference: https://github.com/facebookresearch/flow_matching/blob/main/examples/2d_flow_matching.ipynb
"""
# Importing Libraries
import math

import torch
from accelerate import Accelerator
from accelerate.utils import set_seed

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
import copy
import time
import logging
from engines.training.core.initializers import create_loss_fn
from engines.training.core.functions import (
	get_lr,
	update_ema,
	synchronize_gradients,
)
from engines.training import toy_evaluate
from models.toy_mlp import MLP
from data.toy import sample_2d, num_classes_2d
from utils.logging import get_logger

# Initializing Logger
logger = get_logger()
logger.setLevel(logging.INFO)


def main(args: dict) -> None:
	# ----------------------------------------------------------------------- #
	# Parameters in config file
	# ----------------------------------------------------------------------- #

	# Basic
	experiment_name = args.get("experiment_name")

	# Data
	target = args["data"]["target"]

	# Model
	model_name = args["model"]["model_name"]
	model_arguments = args["model"]["model_arguments"]

	# Checkpoints
	checkpoint_dir = args["checkpoints"]["checkpoint_dir"]
	log_every = args["checkpoints"]["log_every"]
	overwrite = args["checkpoints"]["overwrite"]

	# Optimization
	args_optim = args["optimization"]
	max_train_steps = args_optim["max_train_steps"]
	batch_size = args_optim["batch_size"]
	loss_function_params = args_optim["loss_function_params"]
	optimizer_params = args_optim["optimizer_params"]
	warmup_steps = optimizer_params["warmup_steps"] or 0
	max_grad_norm = args_optim["max_grad_norm"]
	ema_decay = args_optim["ema_decay"]
	seed = args_optim["seed"]

	# ----------------------------------------------------------------------- #
	# Setup Accelerator, Logging, and Reproducibility
	# ----------------------------------------------------------------------- #

	# Updated Paths
	run_dir = os.path.join(checkpoint_dir, experiment_name)
	weights_path = os.path.join(run_dir, "weights.pt")
	if int(os.environ.get("RANK", 0)) == 0:
		os.makedirs(run_dir, exist_ok=True)

	# Initialize Accelerator
	accelerator = Accelerator(mixed_precision="no")
	device = accelerator.device

	# Skip a finished run, unless overwrite is set to train and sample it again
	if not overwrite and os.path.exists(os.path.join(run_dir, "samples.npz")):
		if accelerator.is_main_process:
			logger.info(f"Already trained and sampled, skipping: {run_dir}")
		return None

	# Skip training if the weights already exist, and only sample
	if not overwrite and os.path.exists(weights_path):
		if accelerator.is_main_process:
			logger.info(f"Weights exist, skipping training: {weights_path}")
			toy_evaluate.main(args)
		accelerator.wait_for_everyone()
		return None

	# Set seed for reproducibility
	set_seed(seed + accelerator.process_index)

	# ----------------------------------------------------------------------- #
	# Create Model
	# ----------------------------------------------------------------------- #

	# Load Model
	if model_name == "MLP":
		model = MLP(**model_arguments)
	else:
		assert False, f"Unknown toy model {model_name!r}"
	model = model.to(device)

	# EMA Model
	ema = copy.deepcopy(model).to(device)
	for param in ema.parameters():
		param.requires_grad = False

	# ----------------------------------------------------------------------- #
	# Create Loss Function, Optimizer, and Data
	# ----------------------------------------------------------------------- #

	# Loss Function
	loss_fn = create_loss_fn(loss_function_params["loss_function_name"], loss_function_params).to(device)

	# Setup Optimizer
	optimizer = torch.optim.Adam(
		model.parameters(),
		lr=optimizer_params["learning_rate"],
		betas=(optimizer_params["adam_beta1"], optimizer_params["adam_beta2"]),
		weight_decay=optimizer_params["adam_weight_decay"],
		eps=optimizer_params["adam_epsilon"],
	)

	# Class-Conditional Check
	num_classes = model_arguments["num_classes"]
	if num_classes > 0:
		assert target in num_classes_2d, f"Class-conditional runs support {list(num_classes_2d)}, not {target!r}"
		assert num_classes == num_classes_2d[target], f"{target} has {num_classes_2d[target]} classes, not {num_classes}"

	# Batch Size per Process
	# The remainder would be dropped silently, so a batch size that does not divide
	# across the processes is rejected rather than floored.
	assert math.log2(accelerator.num_processes).is_integer(), \
		f"Number of processes {accelerator.num_processes} must be a power of two."
	assert batch_size % accelerator.num_processes == 0, \
		f"batch_size {batch_size} must be divisible by the number of processes "\
		f"{accelerator.num_processes}."
	local_batch_size = batch_size // accelerator.num_processes

	# Next Batch Function, returning (images, model_kwargs)
	# Each process draws its own data, from a seed offset by its index.
	data_seed = seed + accelerator.process_index
	generator = torch.Generator().manual_seed(data_seed)
	def next_batch():
		points, labels = sample_2d(target, local_batch_size, generator, device)
		if num_classes > 0:
			return points, {"y": labels}
		return points, {}

	# Prepare models for training: Ensure EMA is initialized with synced weights
	update_ema(ema, model, decay=0)

	# Prepare models for training: Set model to train.
	model.train()

	# Prepare models for training: Set EMA model to eval mode
	ema.eval()

	# ----------------------------------------------------------------------- #
	# Training Setup
	# ----------------------------------------------------------------------- #

	# Prepare everything with accelerator.
	model, optimizer = accelerator.prepare(model, optimizer)

	# Module the Loss Runs On
	# Every BiFM loss calls the model several times per step, so the loss runs on the
	# unwrapped module and synchronize_gradients reduces by hand.
	loss_model = getattr(model, "module", model)

	# Log training setup summary
	if accelerator.is_main_process:
		logger.info(f"Training setup for {experiment_name}:")
		logger.info(f"- Batch Size (per process): {local_batch_size}")
		logger.info(f"- Effective Global Batch Size: {local_batch_size*accelerator.num_processes}")
		logger.info(f"- Total Training Steps: {max_train_steps}")

	# ----------------------------------------------------------------------- #
	# Training Loop
	# ----------------------------------------------------------------------- #
	
	diverged = False
	started = time.time()
	for global_step in range(max_train_steps):
		# Update learning rate with warmup
		current_lr = get_lr(global_step, optimizer_params["learning_rate"], warmup_steps)
		for param_group in optimizer.param_groups:
			param_group['lr'] = current_lr

		# Model Arguments
		images, model_kwargs = next_batch()

		# Forward Pass and Loss Calculation
		loss, _ = loss_fn(
			model = loss_model,
			images = images,
			model_kwargs = model_kwargs,
			global_step = torch.tensor(float(global_step), device=device)
		)
		loss_mean = loss.mean()

		# Optimization
		# With max_grad_norm null, the gradient norm is only measured, not clipped.
		accelerator.backward(loss_mean)
		synchronize_gradients(model)
		if max_grad_norm is None:
			grad_norm = accelerator.clip_grad_norm_(model.parameters(), float("inf"))
		else:
			grad_norm = accelerator.clip_grad_norm_(model.parameters(), max_grad_norm)

		# Break if training has diverged on any process
		finite = torch.isfinite(accelerator.gather(loss_mean.detach())).all()
		if not (finite and torch.isfinite(grad_norm)):
			diverged = True
			break

		optimizer.step()
		optimizer.zero_grad(set_to_none=True)

		# EMA Update
		# An ema_decay of 0 keeps no EMA, so the EMA weights are the trained weights.
		update_ema(ema, loss_model, decay=ema_decay)

		# Log the Loss
		if (global_step + 1) % log_every == 0:
			loss_value = accelerator.gather(loss_mean).mean().detach().item()
			if accelerator.is_main_process:
				logger.info(f"Step {global_step + 1}: loss = {loss_value:.4f}")

	# Checkpointing
	accelerator.wait_for_everyone()
	if accelerator.is_main_process:
		torch.save({
			"model": loss_model.state_dict(),
			"ema": ema.state_dict(),
		}, weights_path)
		logger.info(f"Trained {experiment_name} in {time.time() - started:.1f}s{'  DIVERGED' if diverged else ''}")

	# ----------------------------------------------------------------------- #
	# Evaluation
	# ----------------------------------------------------------------------- #
	
	if accelerator.is_main_process:
		toy_evaluate.main(args)

	# Wait for all processes to finish before the next experiment.
	accelerator.wait_for_everyone()
