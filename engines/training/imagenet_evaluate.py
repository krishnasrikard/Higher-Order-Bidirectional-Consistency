"""
Reference: https://github.com/zhuyu-cs/MeanFlow/
"""
# Importing Libraries
import numpy as np
import math
from PIL import Image

import torch
import torchvision
import torch.distributed as dist
from diffusers.models import AutoencoderKL

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
import json, shutil
from tqdm import tqdm
import logging
from engines.training.core.functions import (
	load_model,
	load_sampler
)
from engines.training.evaluator import Evaluator
from data.dataset import HFImageDataset, center_crop_arr
from utils.logging import get_logger

# Initializing Logger
logger = get_logger()
logger.setLevel(logging.INFO)


# --------------------------------------------------------------------------------------------------
# Helper Functions
# --------------------------------------------------------------------------------------------------

def save_image_folder_as_npz(img_dir: str, npz_path: str) -> str:
	"""
	Reads all .png samples from a directory and saves them into a single npz file under
	the "arr_0" key, matching the format expected by `Evaluator.read_activations`.

	Args:
		img_dir (str): Directory containing the generated .png samples.
		npz_path (str): Destination path for the saved npz file.

	Returns:
		str: The `npz_path` the images were saved to.
	"""
	files = sorted(f for f in os.listdir(img_dir) if f.endswith(".png"))
	assert len(files) > 0, f"No .png samples found in {img_dir}"
	images = np.stack([
		np.asarray(Image.open(os.path.join(img_dir, fname)).convert("RGB"), dtype=np.uint8)
		for fname in tqdm(files)
	], axis=0)
	os.makedirs(os.path.dirname(npz_path), exist_ok=True)
	np.savez(npz_path, arr_0=images)
	return npz_path


def save_reference_batch_as_npz(data_dir: str, split: str, resolution: int, max_images: int, npz_path: str) -> str:
	"""
	Notes:
	- Saves real ImageNet reference images into a single npz file under the "arr_0" key,
	matching the format expected by `Evaluator.read_activations`.
	- Images are preprocessed with `center_crop_arr`, the same ADM/DiT transform used to build
	the training latents in `data/dataset.py`. A plain square resize would distort the aspect
	ratio and put the reference on a different distribution than the generated samples.
	- This is only a fallback. For numbers that are directly comparable to published results
	(SiT / REPA / BiFM), point `ref_npz_path` at ADM's official reference batch
	`VIRTUAL_imagenet256_labeled.npz` instead; it is used as-is when the file already exists.

	Args:
		data_dir (str): Root directory of the ImageNet latents dataset.
		split (str): "train" or "val".
		resolution (int): Target image resolution.
		max_images (int): Maximum number of reference images to save.
		npz_path (str): Destination path for the saved npz file.

	Returns:
		str: The `npz_path` the images were saved to.
	"""
	# Load ImageNet dataset
	dataset = HFImageDataset(data_dir, split=split)
	data = dataset.img_dataset

	# Limit to max_images
	n_ref = min(max_images, len(data))
	images = np.stack([
		np.asarray(
			center_crop_arr(data[i]["image"].convert("RGB"), resolution),
			dtype=np.uint8
		)
		for i in tqdm(range(n_ref))
	], axis=0)
	os.makedirs(os.path.dirname(npz_path), exist_ok=True)
	np.savez(npz_path, arr_0=images)
	return npz_path


# Main function
def main(args):
	"""
	Run sampling and evaluation.
	"""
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
	global_seed = args_ckpt.get("global_seed")
	resume_checkpoint_path = args_ckpt.get("resume_checkpoint_path")
	samples_dir = args_ckpt.get("samples_dir")
	per_proc_batch_size = args_ckpt.get("per_proc_batch_size")
	num_fid_samples = args_ckpt.get("num_fid_samples")
	generate_samples = args_ckpt.get("generate_samples")
	compute_metrics = args_ckpt.get("compute_metrics")
	fid_ref = args_ckpt.get("fid_ref", "train")
	ref_npz_path = args_ckpt.get("ref_npz_path")

	# Distributed Training
	distributed = args.get("distributed", False)
	rank = args.get("rank", 0)
	local_rank = args.get("local_rank", 0)
	world_size = args.get("world_size", 1)
	dist_url = args.get("dist_url", "tcp://127.0.0.1:23456")
	dist_backend = args.get("dist_backend", "nccl")
	
	# ----------------------------------------------------------------------- #
	# Setup, Logging, and Reproducibility
	# ----------------------------------------------------------------------- #
	
	# Setup distributed training
	torch.backends.cuda.matmul.allow_tf32 = True
	assert torch.cuda.is_available(), "Sampling with DDP requires at least one GPU"
	torch.set_grad_enabled(False)

	# Setup DDP
	device = local_rank
	seed = global_seed * world_size + rank
	torch.manual_seed(seed)
	torch.cuda.set_device(device)
	print(f"Starting rank={rank}, seed={seed}, world_size={world_size}.")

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
	
	model = load_model(
		model_name=model_name,
		model_arguments=model_arguments
	)
	model.to(device)
	
	# Load checkpoint
	if resume_checkpoint_path is None:
		assert False, "Checkpoint path must be provided."
	else:
		assert os.path.exists(resume_checkpoint_path), "Checkpoint path does not exist."
	
	checkpoint = torch.load(resume_checkpoint_path, map_location=f'cuda:{device}')
	if 'ema' in checkpoint:
		state_dict = checkpoint['ema']
	else:
		state_dict = checkpoint
	model.load_state_dict(state_dict, strict=True)
	model.eval()

	# Load Sampler
	sampler_fn = load_sampler(sampler_name=sampler_name)

	# Create VAE for decoding samples
	# REPA trained on MSE and decodes using EMA weights. We are following the same approach here.
	vae = AutoencoderKL.from_pretrained(f"stabilityai/sd-vae-ft-ema").to(device)
	vae.eval()

	# Here is a trick from IMM. https://github.com/lumalabs/imm/blob/main/training/encoders.py
	latents_scale = torch.tensor(
		[0.18215, 0.18215, 0.18215, 0.18215]
	).view(1, 4, 1, 1).to(device)
	latents_bias = torch.tensor(
		[0., 0., 0., 0.]
	).view(1, 4, 1, 1).to(device)

	# ----------------------------------------------------------------------- #
	# Generation
	# ----------------------------------------------------------------------- #

	# Create folder to save samples
	ckpt_filename = os.path.splitext(os.path.basename(resume_checkpoint_path))[0]
	exp_samples_foldername = \
		f"{experiment_name}-ckpt={ckpt_filename}-cfg_scale={sampler_arguments.get('cfg_scale')}-num_steps={sampler_arguments.get('num_steps')}-seed={global_seed}"
	eval_dir = os.path.join(samples_dir, exp_samples_foldername)
	img_dir = os.path.join(eval_dir, "images")

	# Skip this run entirely if it has already been evaluated. All ranks compute the
	# same path, so every rank returns together, keeping DDP barriers consistent.
	if os.path.exists(os.path.join(eval_dir, "metrics.json")):
		if rank == 0:
			print(f"Skipping: metrics.json already exists at {eval_dir}")
		return

	if generate_samples:
		# Logging
		if rank == 0:
			os.makedirs(eval_dir, exist_ok=True)
			os.makedirs(img_dir, exist_ok=True)
			print(f"Saving .png samples at {eval_dir}")

		# Batch sizes
		n = per_proc_batch_size
		global_batch_size = n * world_size
		assert num_fid_samples % global_batch_size == 0, (
			f"num_fid_samples ({num_fid_samples}) must be divisible by global_batch_size "
			f"({global_batch_size}) to ensure fake and real sample counts are equal."
		)
		total_samples = int(math.ceil(num_fid_samples / global_batch_size) * global_batch_size)
		ref_dataset = HFImageDataset(data_dir, split=fid_ref)
		assert total_samples <= len(ref_dataset), (
			f"total_samples ({total_samples}) exceeds the number of real {fid_ref} images "
			f"({len(ref_dataset)}). Reduce num_fid_samples or per_proc_batch_size."
		)

		# Logging
		if rank == 0:
			print(f"Total number of images that will be sampled: {total_samples}")
			print(f"Model Name: {model_name}")
			print(f"Model Arguments: {model_arguments}")
			print(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
			print(f"Sampler Name: {sampler_name}")
			print(f"Sampler Arguments: {sampler_arguments}")

		# Iterations
		samples_needed_this_gpu = int(total_samples // world_size)
		assert samples_needed_this_gpu % n == 0, "samples_needed_this_gpu must be divisible by the per-GPU batch size"
		iterations = int(samples_needed_this_gpu // n)
		pbar = range(iterations)
		pbar = tqdm(pbar) if rank == 0 else pbar
		total = 0

		for _ in pbar:
			# Sample noise at full resolution of ImageNet-256x256 latent
			z = torch.randn(n, model.in_channels, latent_size, latent_size, device=device)
			y = torch.randint(0, model_arguments["num_classes"], (n,), device=device)

			# Sample images using sampler
			with torch.no_grad():
				# Generate Samples
				samples = sampler_fn(
					model=model,
					latents=z,
					y=y,
					**sampler_arguments,
				).to(torch.float32)

				# Decode latent samples to images
				samples = vae.decode(samples / latents_scale + latents_bias).sample

				# Convert to [0, 255] range
				samples = (samples + 1) / 2.0
				samples = torch.clamp(
					255.0 * samples, 0, 255
				).permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()

				# Save samples
				for i, sample in enumerate(samples):
					index = i * world_size + rank + total
					Image.fromarray(sample).save(
						os.path.join(img_dir, f"{index:06d}.png")
					)
			total += global_batch_size

	# ----------------------------------------------------------------------- #
	# Evaluation
	# ----------------------------------------------------------------------- #

	# Barrier so every rank has finished saving its samples before rank 0 reads them.
	if world_size > 1 and dist.is_initialized():
		dist.barrier()

	# Calculate metrics (only on rank 0) using the ADM Evaluator.
	if rank == 0 and compute_metrics:
		# Evaluator
		print ("Computing Evaluation Metrics")
		evaluator = Evaluator(device)

		# Create Reference npz if it doesn't exist
		if not os.path.exists(ref_npz_path):
			print(f"Saving {fid_ref} reference batch to {ref_npz_path}")
			save_reference_batch_as_npz(
				data_dir, fid_ref, resolution, num_fid_samples, ref_npz_path
			)

		# ADM's official reference batches (e.g. VIRTUAL_imagenet256_labeled.npz) ship the
		# pooled and spatial statistics directly under "mu"/"sigma"/"mu_s"/"sigma_s" instead
		# of raw images under "arr_0". Using them is what makes FID comparable to published
		# numbers, so detect that layout and skip the activation pass, which would otherwise
		# fail looking for "arr_0". Reference activations are only needed for precision and
		# recall, which such a batch may not support.
		ref_npz_keys = list(np.load(ref_npz_path).keys())
		ref_has_stats = "mu" in ref_npz_keys
		ref_has_images = "arr_0" in ref_npz_keys
		print(f"Reference batch {os.path.basename(ref_npz_path)} keys: {ref_npz_keys}")

		# Create Sample npz if it doesn't exist
		sample_npz_path = os.path.join(eval_dir, "samples.npz")
		print(f"Saving sample batch to {sample_npz_path}")
		save_image_folder_as_npz(img_dir, sample_npz_path)

		# Reference Batch
		print ("Computing/Reading Reference Batch Activations and Statistics:")
		if ref_has_stats:
			print("Reference batch provides precomputed statistics; skipping activations.")
			ref_acts = None
			ref_stats, ref_stats_spatial = evaluator.read_statistics(ref_npz_path, None)
		else:
			ref_acts = evaluator.read_activations(ref_npz_path)
			ref_stats, ref_stats_spatial = evaluator.read_statistics(ref_npz_path, ref_acts)

		# Sample Batch
		print ("Computing/Reading Sample Batch Activations and Statistics:")
		sample_acts = evaluator.read_activations(sample_npz_path)
		sample_stats, sample_stats_spatial = evaluator.read_statistics(sample_npz_path, sample_acts)

		# Total number of samples
		num_generated_images = int(sample_acts[0].shape[0])

		# A reference of precomputed statistics has no activations to count
		if ref_acts is not None:
			num_real_images = int(ref_acts[0].shape[0])
		else:
			num_real_images = None

		# Precision and Recall
		if ref_acts is not None:
			prec, recall = evaluator.compute_prec_recall(ref_acts[0], sample_acts[0])
		elif ref_has_images:
			prec, recall = evaluator.compute_prec_recall(
				evaluator.read_activations(ref_npz_path)[0], sample_acts[0]
			)
		else:
			print(
				"Reference batch has no 'arr_0' images, so precision and recall cannot be "
				"computed against it. Reporting FID, sFID and IS only."
			)
			prec, recall = None, None

		# Metrics
		results = {
			"fid": float(sample_stats.frechet_distance(ref_stats)),
			"sfid": float(sample_stats_spatial.frechet_distance(ref_stats_spatial)),
			"inception_score": float(evaluator.compute_inception_score(sample_acts[0])),
		}
		if prec is not None:
			results["precision"] = float(prec)
			results["recall"] = float(recall)

		# Logging
		print ("-" * 50)
		print(f"Evaluation Results")
		print ("-" * 50)
		print(f"FID: {results['fid']:.2f}")
		print(f"sFID: {results['sfid']:.2f}")
		print(f"Inception Score: {results['inception_score']:.2f}")
		if "precision" in results:
			print(f"Precision: {results['precision']:.4f}")
			print(f"Recall: {results['recall']:.4f}")

		# Save results
		results['num_generated_images'] = num_generated_images
		results['num_real_images'] = num_real_images
		for key in sampler_arguments:
			results[key] = sampler_arguments[key]

		# Save results
		metrics_file = os.path.join(eval_dir, "metrics.json")
		if os.path.exists(metrics_file):
			with open(metrics_file, 'r') as f:
				existing_results = json.load(f)
			# Add new results to existing results (if any)
			if isinstance(existing_results, list):
				existing_results.append(results)
				results_to_save = existing_results
			else:
				results_to_save = [existing_results, results]
		else:
			results_to_save = results
		with open(metrics_file, 'w') as f:
			json.dump(results_to_save, f, indent=4)
		print(f"Metrics saved to {metrics_file}")

		# Remove the intermediate sample npz to save space (the .png samples are kept)
		os.remove(sample_npz_path)