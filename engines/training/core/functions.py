# Importing Libraries
import numpy as np
import math
from PIL import Image

import torch
import torchvision
from torchvision.utils import make_grid
from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from collections import OrderedDict
import logging
from utils.logging import get_logger
from models.sit import SiT_models
from models.mf_sd3 import MF_SD3
from engines.training.samplers.meanflow_sampler import meanflow_sampler
from engines.training.samplers.meanflow_sd3_sampler import sd3_sampler


# Initializing Logger
logger = get_logger()
logger.setLevel(logging.INFO)


# Load Model
def load_model(
	model_name: str,
	model_arguments: dict
):
	"""
	Loads the model

	Args:
		model_name (str): Name of the model to load
		model_arguments (dict): Arguments for the model
	"""
	if model_name.__contains__("SiT"):
		# Assertions
		if "use_cfg" not in model_arguments:
			assert False, "Model argument 'use_cfg' must be specified in the config file for this training setup."

		# Load Model
		block_kwargs = {
			"fused_attn": model_arguments["fused_attn"],
			"qk_norm": model_arguments["qk_norm"],
		}
		model = SiT_models[model_name](
			input_size = model_arguments["latent_size"],
			num_classes = model_arguments["num_classes"],
			in_channels = model_arguments["in_channels"],
			use_cfg = model_arguments["use_cfg"],
			**block_kwargs
		)
	elif model_name.__contains__("MF_SD3"):
		model = MF_SD3(
			pretrained_model_name_or_path = model_arguments["pretrained_model_name_or_path"],
			lora_rank = model_arguments["lora_rank"],
			lora_alpha = model_arguments["lora_alpha"],
			lora_dropout = model_arguments["lora_dropout"],
			lora_target_modules = model_arguments["lora_target_modules"],
			lora_exclude_modules = model_arguments.get("lora_exclude_modules"),
			lora_init = model_arguments.get("lora_init", "gaussian"),
			timestep_scale = model_arguments["timestep_scale"],
			base_dtype = model_arguments["base_dtype"],
			embed_t = model_arguments.get("embed_t", False),
			interval_init = model_arguments.get("interval_init", "default"),
			guidance_embed = model_arguments.get("guidance_embed", False),
		)
	else:
		assert False, "Model name not found"

	return model


# Load Sampler
def load_sampler(
	sampler_name: str
):
	if sampler_name == "meanflow_sampler":
		sampler = meanflow_sampler
	elif sampler_name == "sd3_sampler":
		sampler = sd3_sampler
	else:
		assert False, "Sampler name not found"

	return sampler


# Get Learning Rate
def get_lr(
	step: int,
	learning_rate: float,
	warmup_steps: int,
	decay_start_step: int = None,
	max_train_steps: int = None,
):
	"""
	Get learning rate with linear warmup, and a linear decay to zero from
	decay_start_step to max_train_steps when decay_start_step is set
	"""
	if warmup_steps > 0 and step < warmup_steps:
		return learning_rate * (step + 1) / warmup_steps
	elif decay_start_step is not None and step >= decay_start_step:
		decay_steps = max_train_steps - decay_start_step
		return learning_rate * (max_train_steps - step) / decay_steps
	else:
		return learning_rate


# Update EMA
@torch.no_grad()
def update_ema(ema_model, model, decay=0.9999):
	"""
	Step the EMA model towards the current model.
	"""
	ema_params = OrderedDict(ema_model.named_parameters())
	model_params = OrderedDict(model.named_parameters())

	for name, param in model_params.items():
		name = name.replace("module.", "")
		ema_params[name].mul_(decay).add_(param.data, alpha=1 - decay)


# Synchronise gradients that DDP did not reduce itself
def synchronize_gradients(model: torch.nn.Module) -> None:
	"""
	All-reduces gradients across ranks when the forward bypassed the DDP wrapper.

	The loss runs on model.module, so DDP's own reducer never fires and gradients
	would otherwise stay local to each rank with no error raised.

	Args:
		model (torch.nn.Module): The prepared model, wrapped or not.
	"""
	# Only synchronize if the model is wrapped in DDP
	if not isinstance(model, torch.nn.parallel.DistributedDataParallel):
		return

	# Flatten into One Buffer
	# One collective for all gradients. Reducing per tensor is latency bound.
	gradients = [
		p.grad for p in model.module.parameters()
		if p.requires_grad and p.grad is not None
	]

	# If there are no gradients, return early
	if not gradients:
		return

	# All-reduce and unflatten
	flat = torch._utils._flatten_dense_tensors(gradients)
	torch.distributed.all_reduce(flat, op=torch.distributed.ReduceOp.SUM)
	flat /= torch.distributed.get_world_size()
	for gradient, reduced in zip(
		gradients, torch._utils._unflatten_dense_tensors(flat, gradients)
	):
		gradient.copy_(reduced)


# Set requires_grad flag for all parameters in a model
def requires_grad(model, flag=True):
	"""
	Set requires_grad flag for all parameters in a model.
	"""
	for p in model.parameters():
		p.requires_grad = flag


# Create Logger
def create_logger(logging_dir):
	"""
	Create a logger that writes to a log file and stdout.
	"""
	logging.basicConfig(
		level=logging.INFO,
		format='[\033[34m%(asctime)s\033[0m] %(message)s',
		datefmt='%Y-%m-%d %H:%M:%S',
		handlers=[logging.StreamHandler(), logging.FileHandler(f"{logging_dir}/log.txt")]
	)
	logger = logging.getLogger(__name__)
	return logger


# Converts array to grid
def array2grid(x):
	nrow = round(math.sqrt(x.size(0)))
	x = make_grid(x.clamp(0, 1), nrow=nrow, value_range=(0, 1))
	x = x.mul(255).add_(0.5).clamp_(0, 255).permute(1, 2, 0).to('cpu', torch.uint8).numpy()
	return x


# Writes a grid of the first few samples
def save_preview_grid(img_dir: str, out_path: str, n: int = 16) -> str:
	"""
	Saves a square grid of the first n .png files in a folder.

	Args:
		img_dir (str): Folder holding the .png samples.
		out_path (str): Destination .png path for the grid.
		n (int): Number of samples to include.

	Returns:
		str: The path written.
	"""
	files = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))[:n]
	assert len(files) > 0, f"No .png samples found in {img_dir}"

	images = np.stack([
		np.asarray(Image.open(os.path.join(img_dir, f)).convert("RGB"), dtype=np.uint8)
		for f in files
	])
	tensor = torch.from_numpy(images).permute(0, 3, 1, 2).float() / 255.0
	Image.fromarray(array2grid(tensor)).save(out_path)

	return out_path


# Sample from Posterior
@torch.no_grad()
def sample_posterior_with_moments(moments, latents_scale=1., latents_bias=0.):
	posterior = DiagonalGaussianDistribution(moments)
	z = posterior.sample()
	z = z * latents_scale + latents_bias
	return z 

@torch.no_grad()
def sample_posterior(moments, latents_scale=1., latents_bias=0.):
	mean, std = torch.chunk(moments, 2, dim=1)
	z = mean + std * torch.randn_like(mean)
	z = (z - latents_bias) * latents_scale
	return z 