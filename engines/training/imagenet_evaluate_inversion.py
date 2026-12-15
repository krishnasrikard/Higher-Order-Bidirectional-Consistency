"""
Evaluates inversion and reconstruction of a class-conditional ImageNet model.
"""
# Importing Libraries
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.distributed as dist
import torchvision
from torch.utils.data import DataLoader
from diffusers.models import AutoencoderKL

from torchmetrics import MeanMetric, MeanSquaredError, PeakSignalNoiseRatio
from torchmetrics import StructuralSimilarityIndexMeasure
from torchmetrics.image.lpip import LearnedPerceptualImagePatchSimilarity

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
import json
from tqdm import tqdm
from utils.distributed import AllReduce
from engines.training.core.functions import load_model
from data.dataset import HFImgLatentDataset

# Scale of the sd-vae-ft-mse latents, as in imagenet_train.py
latents_scale = 0.18215

# Normalization of the torchvision ResNet-50
classifier_mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
classifier_std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


# Integrate the Sampler
@torch.no_grad()
def integrate(
	model: nn.Module,
	z: torch.Tensor,
	t_start: float,
	t_end: float,
	num_steps: int,
	y: torch.Tensor,
	cfg_scale: float = 1.0,
) -> torch.Tensor:
	"""
	Integrates from t_start to t_end with the step interval passed as h.

	Args:
		model (nn.Module): Class-conditional average-velocity model.
		z (torch.Tensor): Starting latents.
		t_start (float): Starting time, 0.0 to invert and 1.0 to generate.
		t_end (float): Final time.
		num_steps (int): Number of steps.
		y (torch.Tensor): Class labels.
		cfg_scale (float): Classifier-free guidance scale. 1.0 is no guidance.

	Returns:
		torch.Tensor: The latents at t_end.
	"""
	# Guidance doubles the batch, with the null class in the second half
	do_cfg = cfg_scale > 1.0
	if do_cfg:
		num_classes = getattr(model, "module", model).num_classes
		y = torch.cat([y, torch.full_like(y, num_classes)], dim=0)

	batch_size = z.shape[0]
	times = torch.linspace(t_start, t_end, num_steps + 1, device=z.device)
	for index in range(num_steps):
		t_cur, t_next = times[index], times[index + 1]
		t = torch.full((batch_size,), float(t_cur), device=z.device)
		h = torch.full_like(t, float(t_cur - t_next))

		if do_cfg:
			z_in = torch.cat([z, z])
			t_in = torch.cat([t, t])
			h_in = torch.cat([h, h])
			u = model(z_in, t_in, h=h_in, y=y)
			u_cond, u_uncond = u.chunk(2, dim=0)
			u = u_uncond + cfg_scale * (u_cond - u_uncond)
		else:
			u = model(z, t, h=h, y=y)

		z = z - (t_cur - t_next) * u

	return z


# Decode Latents
@torch.no_grad()
def decode(vae: AutoencoderKL, latents: torch.Tensor) -> torch.Tensor:
	"""
	Decodes scaled latents to images in [0, 1].

	Args:
		vae (AutoencoderKL): VAE decoder.
		latents (torch.Tensor): Scaled latents.

	Returns:
		torch.Tensor: Images in [0, 1].
	"""
	images = vae.decode(latents.float() / latents_scale).sample
	return ((images + 1) / 2).clamp(0, 1)


# Classify Images
@torch.no_grad()
def classify(classifier: nn.Module, images: torch.Tensor) -> torch.Tensor:
	"""
	Classifies images in [0, 1], resized to 256 and center-cropped to 224.

	Args:
		classifier (nn.Module): ImageNet classifier.
		images (torch.Tensor): Images in [0, 1].

	Returns:
		torch.Tensor: Logits over the 1000 classes.
	"""
	images = F.interpolate(
		images, size=256, mode="bilinear", antialias=True, align_corners=False
	)
	offset = (256 - 224) // 2
	images = images[:, :, offset:offset + 224, offset:offset + 224]
	mean = classifier_mean.to(images.device)
	std = classifier_std.to(images.device)
	return classifier((images - mean) / std)


# Image Similarity Metrics
def similarity_metrics(device: int) -> dict:
	"""
	Creates the PIE-Bench background-preservation metrics that the BiFM paper reports.

	Args:
		device (int): Device to place the metrics on.

	Returns:
		dict: MSE, PSNR, SSIM and LPIPS metrics, for images in [0, 1].
	"""
	lpips = LearnedPerceptualImagePatchSimilarity(net_type="vgg", normalize=True)
	return {
		"mse": MeanSquaredError().to(device),
		"psnr": PeakSignalNoiseRatio(data_range=1.0, dim=(1, 2, 3)).to(device),
		"ssim": StructuralSimilarityIndexMeasure(data_range=1.0).to(device),
		"lpips": lpips.to(device),
	}


# Main function
def main(args: dict) -> None:
	# ----------------------------------------------------------------------------------
	# Parameters in config file
	# ----------------------------------------------------------------------------------

	# Basic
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
	sampler_arguments = args.get("sampler").get("sampler_arguments")
	num_steps = sampler_arguments.get("num_steps")
	cfg_scale = sampler_arguments.get("cfg_scale", 1.0)

	# Checkpoints
	args_ckpt = args.get("checkpoints")
	global_seed = args_ckpt.get("global_seed")
	resume_checkpoint_path = args_ckpt.get("resume_checkpoint_path")
	samples_dir = args_ckpt.get("samples_dir")
	per_proc_batch_size = args_ckpt.get("per_proc_batch_size")

	# Distributed
	distributed = args.get("distributed", False)
	rank = args.get("rank", 0)
	local_rank = args.get("local_rank", 0)
	world_size = args.get("world_size", 1)

	# ----------------------------------------------------------------------------------
	# Setup
	# ----------------------------------------------------------------------------------

	# Device and seed
	torch.backends.cuda.matmul.allow_tf32 = True
	assert torch.cuda.is_available(), "Reconstruction needs at least one GPU."
	torch.set_grad_enabled(False)
	device = local_rank
	torch.manual_seed(global_seed * world_size + rank)
	torch.cuda.set_device(device)

	# Output folder. Every rank computes the same path, so all of them skip together.
	ckpt_filename = os.path.splitext(os.path.basename(resume_checkpoint_path))[0]
	eval_foldername = (
		f"{experiment_name}-ckpt={ckpt_filename}-reconstruction"
		f"-cfg_scale={cfg_scale}-num_steps={num_steps}-seed={global_seed}"
	)
	eval_dir = os.path.join(samples_dir, eval_foldername)
	metrics_file = os.path.join(eval_dir, "reconstruction_metrics.json")
	if os.path.exists(metrics_file):
		if rank == 0:
			print (f"Skipping: metrics already exist at {eval_dir}")
		return
	if rank == 0:
		os.makedirs(eval_dir, exist_ok=True)

	# ----------------------------------------------------------------------------------
	# Model, VAE and Classifier
	# ----------------------------------------------------------------------------------

	# Assertions. Guidance needs the null-class embedding of a use_cfg model.
	use_cfg = model_arguments.get("use_cfg", False)
	assert cfg_scale <= 1.0 or use_cfg, "cfg_scale above 1 needs a model with use_cfg."
	assert resolution % 8 == 0, "Image size must be divisible by 8 (for the VAE)."
	assert os.path.exists(resume_checkpoint_path), "Checkpoint path does not exist."

	# Model, on the latent grid of the VAE
	model_arguments.setdefault("in_channels", 4)
	model_arguments.setdefault("latent_size", resolution // 8)
	model = load_model(model_name=model_name, model_arguments=model_arguments)
	model.to(device)
	checkpoint = torch.load(resume_checkpoint_path, map_location=f"cuda:{device}")
	state_dict = checkpoint["ema"] if "ema" in checkpoint else checkpoint
	model.load_state_dict(state_dict, strict=True)
	model.eval()

	# VAE, decoding with the EMA weights as imagenet_evaluate.py does
	vae = AutoencoderKL.from_pretrained("stabilityai/sd-vae-ft-ema").to(device)
	vae.eval()

	# ImageNet classifier for the class the reconstruction keeps
	weights = torchvision.models.ResNet50_Weights.IMAGENET1K_V1
	classifier = torchvision.models.resnet50(weights=weights).to(device)
	classifier.eval()

	# ----------------------------------------------------------------------------------
	# Data
	# ----------------------------------------------------------------------------------

	# All validation images
	dataset = HFImgLatentDataset("sdvae-ft-mse-f8d4", data_dir, split="val")
	total_images = len(dataset)

	# Distributed Sampler
	if distributed and world_size > 1:
		sampler = torch.utils.data.distributed.DistributedSampler(
			dataset, num_replicas=world_size, rank=rank, shuffle=False
		)
	else:
		sampler = None

	# DataLoader
	dataloader = DataLoader(
		dataset,
		batch_size=per_proc_batch_size,
		shuffle=False,
		sampler=sampler,
		num_workers=4,
		pin_memory=True,
		drop_last=False,
	)

	# ----------------------------------------------------------------------------------
	# Metrics
	# ----------------------------------------------------------------------------------

	# Similarity to the source image, as in the BiFM paper. The VAE round trip alone is
	# the best any model can reach through this VAE.
	similarity = {
		"reconstruction": similarity_metrics(device),
		"vae": similarity_metrics(device),
	}
	recon_top1_metric = MeanMetric().to(device)

	# Whether the inversion reaches noise
	inverted_mean_metric = MeanMetric().to(device)
	inverted_sq_metric = MeanMetric().to(device)

	# Logging
	if rank == 0:
		print (f"Reconstructing {total_images} validation images, NFE {num_steps}")
		print (f"CFG {cfg_scale}")

	# ----------------------------------------------------------------------------------
	# Inversion and Reconstruction Loop
	# ----------------------------------------------------------------------------------

	# Progress bar on rank 0
	preview = None
	if rank == 0:
		pbar = tqdm(dataloader, desc="Inverting & Reconstructing")
	else:
		pbar = dataloader
	for moments, images, labels in pbar:
		# Source latents, the posterior mean
		moments = moments.to(device, non_blocking=True)
		labels = labels.to(device, non_blocking=True).long()
		images = images.to(device, non_blocking=True).float() / 255.0
		source = torch.chunk(moments, 2, dim=1)[0] * latents_scale

		# Invert, then generate again under the source class
		inverted = integrate(model, source, 0.0, 1.0, num_steps, labels, cfg_scale)
		inverted = inverted.float()
		reconstructed = integrate(
			model, inverted, 1.0, 0.0, num_steps, labels, cfg_scale
		)

		# Decode
		source_images = decode(vae, source)
		reconstructed_images = decode(vae, reconstructed)

		# Similarity of the reconstruction and the VAE round trip to the source image
		outputs = {
			"reconstruction": reconstructed_images,
			"vae": source_images,
		}
		for name, output in outputs.items():
			for metric in similarity[name].values():
				metric.update(output, images)

		# Reconstruction accuracy and inversion
		recon_predictions = classify(classifier, reconstructed_images).argmax(1)
		recon_top1_metric.update((recon_predictions == labels).float())
		inverted_mean_metric.update(inverted.mean())
		inverted_sq_metric.update(inverted.pow(2).mean())

		# Preview of the first batch, with rows of source and reconstruction
		if preview is None:
			count = min(8, source_images.shape[0])
			rows = [images[:count], reconstructed_images[:count]]
			preview = torch.stack(rows, 1).flatten(0, 1).cpu()

	# ----------------------------------------------------------------------------------
	# Results
	# ----------------------------------------------------------------------------------

	# Local metrics
	values = {}
	for name, metrics in similarity.items():
		for key, metric in metrics.items():
			values[f"{name}_{key}"] = metric.compute()
	values.update({
		"reconstruction_top1": recon_top1_metric.compute(),
		"inverted_mean": inverted_mean_metric.compute(),
		"inverted_sq": inverted_sq_metric.compute(),
	})

	# Synchronize metrics across all devices
	if distributed and world_size > 1:
		values = {key: AllReduce.apply(value) for key, value in values.items()}
	inverted_var = values.pop("inverted_sq") - values["inverted_mean"].pow(2)
	values["inverted_std"] = inverted_var.sqrt()
	results = {key: float(value) for key, value in values.items()}

	if rank == 0:
		# Logging
		print ("-" * 50)
		print ("Reconstruction Results")
		print ("-" * 50)
		for key, value in results.items():
			print (f"{key}: {value:.4f}")

		# Save results
		results.update({"num_images": total_images})
		results.update(sampler_arguments)
		with open(metrics_file, "w") as f:
			json.dump(results, f, indent=4)
		print (f"Reconstruction metrics saved to {metrics_file}")

		# Save the preview grid
		grid_path = os.path.join(eval_dir, "reconstruction_grid.png")
		torchvision.utils.save_image(preview, grid_path, nrow=2, padding=2)

	# Every rank waits for rank 0 to finish writing
	if world_size > 1 and dist.is_initialized():
		dist.barrier()


# Main Execution
if __name__ == "__main__":
	# Check the shapes with random latents and a small untrained SiT
	model = load_model(
		model_name="SiT-S/2",
		model_arguments={
			"num_classes": 1000,
			"in_channels": 4,
			"latent_size": 32,
			"use_cfg": False,
			"fused_attn": False,
			"qk_norm": False,
		},
	)
	model.eval()
	z = torch.randn(2, 4, 32, 32)
	y = torch.tensor([0, 1])
	inverted = integrate(model, z, 0.0, 1.0, 2, y)
	reconstructed = integrate(model, inverted, 1.0, 0.0, 2, y)
	print (f"Inverted: {tuple(inverted.shape)}")
	print (f"Reconstructed: {tuple(reconstructed.shape)}")
