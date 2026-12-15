"""
Reference: https://arxiv.org/abs/2603.24942, section 5.3
"""
# Importing Libraries
import numpy as np
import math
from PIL import Image

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader, DistributedSampler
from diffusers.models import AutoencoderKL

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
import json
from tqdm import tqdm
import logging
from engines.training.core.functions import (
	load_model,
	load_sampler
)
from engines.training.evaluator import Evaluator
from engines.training.imagenet_evaluate import save_image_folder_as_npz
from data.dataset import SD3FeatureDataset
from utils.data.sd3_features import center_square
from utils.criteria.clip_similarity import ClipSimilarity
from utils.logging import get_logger

# Initializing Logger
logger = get_logger()
logger.setLevel(logging.INFO)


# ----------------------------------------------------------------------- #
# Helper Functions
# ----------------------------------------------------------------------- #

def load_trainable_weights(
	model: torch.nn.Module,
	checkpoint_path: str,
	weights: str
) -> int:
	"""
	Loads the subset of parameters the run actually trained.

	- Only the LoRA adapters and the interval embedding were saved. The frozen weights
	  come from the released SD3 checkpoint, so the load is deliberately non-strict.
	- A silently half-loaded checkpoint reads as a training failure, so the tensor count
	  is checked rather than trusted.

	Args:
		model (torch.nn.Module): The MF_SD3 model.
		checkpoint_path (str): Path to the .pt file.
		weights (str): "model" for the raw weights, "ema" for the shadow copy.

	Returns:
		int: The step the checkpoint was saved at.
	"""
	checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=False)
	assert weights in checkpoint, \
		f"Checkpoint has no '{weights}' entry, only {sorted(checkpoint.keys())}"

	state = checkpoint[weights]
	_, unexpected = model.load_state_dict(state, strict=False)
	assert not unexpected, f"Checkpoint holds {len(unexpected)} keys the model lacks"

	trainable = sum(1 for _, p in model.named_parameters() if p.requires_grad)
	assert len(state) == trainable, \
		f"Checkpoint holds {len(state)} tensors but the model has {trainable} trainable"

	return checkpoint.get("steps", 0)


def to_uint8(images: torch.Tensor) -> np.ndarray:
	"""
	Converts a batch of images in [0, 1] to uint8 HWC arrays.

	Args:
		images (torch.Tensor): Images of shape (B, C, H, W) in [0, 1].

	Returns:
		np.ndarray: Images of shape (B, H, W, C) as uint8.
	"""
	images = torch.clamp(255.0 * images, 0, 255)

	return images.permute(0, 2, 3, 1).to("cpu", dtype=torch.uint8).numpy()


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
	split = args_data.get("split", "train")
	real_image_dir = args_data.get("real_image_dir")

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
	weights = args_ckpt.get("weights", "ema")
	samples_dir = args_ckpt.get("samples_dir")
	per_proc_batch_size = args_ckpt.get("per_proc_batch_size")
	num_fid_samples = args_ckpt.get("num_fid_samples")
	generate_samples = args_ckpt.get("generate_samples")
	compute_metrics = args_ckpt.get("compute_metrics")
	compute_fid = args_ckpt.get("compute_fid", False)

	# Distributed Training
	distributed = args.get("distributed", False)
	rank = args.get("rank", 0)
	local_rank = args.get("local_rank", 0)
	world_size = args.get("world_size", 1)

	# ----------------------------------------------------------------------- #
	# Setup, Logging, and Reproducibility
	# ----------------------------------------------------------------------- #

	# Setup distributed evaluation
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

	# A fresh MF_SD3 starts LoRA's B matrix and the interval embedding at zero, so
	# skipping the load leaves exactly the released SD3.
	stock = resume_checkpoint_path == "stock"

	# Assertions
	assert resolution % 8 == 0, "Image size must be divisible by 8 (for the VAE encoder)."
	assert resume_checkpoint_path is not None, "Checkpoint path must be provided."
	assert stock or os.path.exists(resume_checkpoint_path), \
		f"Checkpoint path does not exist: {resume_checkpoint_path}"
	assert not stock or model_arguments.get("interval_init") == "zero", \
		"The stock control needs interval_init 'zero', or the interval is not a no-op"

	# Load Model
	model = load_model(
		model_name=model_name,
		model_arguments=model_arguments
	)
	if stock:
		print("Using stock model, skipping checkpoint load.")
		step = 0
	else:
		step = load_trainable_weights(model, resume_checkpoint_path, weights)
	model.to(device)
	model.eval()

	# Load Sampler
	sampler_fn = load_sampler(sampler_name=sampler_name)

	# SD3's own VAE, whose shift and scale the extraction script already applied
	vae = AutoencoderKL.from_pretrained(
		model_arguments["pretrained_model_name_or_path"], subfolder="vae"
	).to(device)
	vae.eval()
	latent_size = resolution // 8

	# Decodes latents back to images in [0, 1]
	def decode_latents(latents: torch.Tensor) -> torch.Tensor:
		latents = latents.to(torch.float32) / vae.config.scaling_factor
		latents = latents + vae.config.shift_factor
		images = vae.decode(latents).sample

		return ((images + 1) / 2.0).clamp(0, 1)

	# ----------------------------------------------------------------------- #
	# Generation
	# ----------------------------------------------------------------------- #

	# Folder to save samples
	ckpt_filename = "stock" if stock else os.path.splitext(
		os.path.basename(resume_checkpoint_path)
	)[0]
	exp_samples_foldername = (
		f"{experiment_name}-ckpt={ckpt_filename}-weights={weights}"
		f"-cfg_scale={sampler_arguments.get('cfg_scale')}"
		f"-num_steps={sampler_arguments.get('num_steps')}"
	)

	# Guidance scale of a guidance-conditioned model
	if sampler_arguments.get("guidance") is not None:
		exp_samples_foldername += f"-guidance={sampler_arguments.get('guidance')}"

	# SD3's timestep shift of the sampling grid, named only when the grid is not even
	time_shift = sampler_arguments.get("time_shift")
	if time_shift is not None and time_shift != 1.0:
		exp_samples_foldername += f"-time_shift={time_shift}"

	# Seed and subfolders
	exp_samples_foldername += f"-seed={global_seed}"
	eval_dir = os.path.join(samples_dir, exp_samples_foldername)
	img_dir = os.path.join(eval_dir, "images")

	# Skip this run entirely if it has already been evaluated. All ranks compute the
	# same path, so every rank returns together, keeping DDP barriers consistent.
	if os.path.exists(os.path.join(eval_dir, "metrics.json")):
		if rank == 0:
			print(f"Skipping: metrics.json already exists at {eval_dir}")
		return

	# Batch sizes
	n = per_proc_batch_size
	global_batch_size = n * world_size
	assert num_fid_samples % global_batch_size == 0, \
		"num_fid_samples must be divisible by per_proc_batch_size * world_size."
	total_samples = int(math.ceil(num_fid_samples / global_batch_size) * global_batch_size)

	# Dataset, which supplies the captions the samples are conditioned on
	dataset = SD3FeatureDataset(
		data_dir, resolution=resolution, split=split, ret_caption=True
	)
	assert total_samples <= len(dataset), \
		f"num_fid_samples ({total_samples}) exceeds the split size ({len(dataset)})."
	assert not compute_fid or len(os.listdir(real_image_dir)) == total_samples, \
		f"real_image_dir must hold exactly {total_samples} images for FID"

	# Null context for guided sampling, expanded per batch
	null_encoder_hidden_states = torch.from_numpy(
		dataset.empty_encoder_hidden_states.astype(np.float32)
	).to(device).unsqueeze(0)
	null_pooled_projections = torch.from_numpy(
		dataset.empty_pooled_projections.astype(np.float32)
	).to(device).unsqueeze(0)

	# Shard the split across ranks so each GPU sees a disjoint subset
	if world_size > 1:
		data_sampler = DistributedSampler(
			dataset, num_replicas=world_size, rank=rank, shuffle=False, drop_last=False
		)
	else:
		data_sampler = None
	dataloader = DataLoader(
		dataset,
		batch_size=per_proc_batch_size,
		sampler=data_sampler,
		shuffle=False,
		num_workers=4,
		pin_memory=True,
		drop_last=False
	)

	# Prompt adherence of the generations
	clip_scorer = ClipSimilarity(clip_model="ViT-L/14", device=device)
	clip_scores = []

	if generate_samples:
		# Logging
		if rank == 0:
			os.makedirs(img_dir, exist_ok=True)
			print(f"Saving .png samples at {eval_dir}")
			print(f"Checkpoint: {resume_checkpoint_path} (step {step:,}, {weights} weights)")
			print(f"Dataset contains {len(dataset):,} images ({data_dir})")
			print(f"Total number of images that will be sampled: {total_samples}")
			print(f"Model Name: {model_name}")
			print(f"Model Parameters: {sum(p.numel() for p in model.parameters()):,}")
			print(f"Sampler Name: {sampler_name}")
			print(f"Sampler Arguments: {sampler_arguments}")
		if world_size > 1 and dist.is_initialized():
			dist.barrier()

		# Iterations
		samples_needed_this_gpu = int(total_samples // world_size)
		assert samples_needed_this_gpu % n == 0, \
			"samples_needed_this_gpu must be divisible by the per-GPU batch size"
		iterations = int(samples_needed_this_gpu // n)
		pbar = tqdm(range(iterations)) if rank == 0 else range(iterations)
		data_iter = iter(dataloader)
		gen_captions = {}
		total = 0

		for _ in pbar:
			# Draw the conditioning, cycling if the shard is exhausted first
			try:
				latents, encoder_hidden_states, pooled_projections, captions = next(data_iter)
			except StopIteration:
				data_iter = iter(dataloader)
				latents, encoder_hidden_states, pooled_projections, captions = next(data_iter)

			latents = latents.float().to(device)
			encoder_hidden_states = encoder_hidden_states.float().to(device)
			pooled_projections = pooled_projections.float().to(device)
			captions = list(captions)

			b = latents.shape[0]

			# Sample noise at the full latent resolution
			z = torch.randn(
				b, vae.config.latent_channels, latent_size, latent_size, device=device
			)

			# The frozen weights are held in reduced precision, so the forward pass runs
			# in the same autocast region the training loop used.
			with torch.autocast("cuda", dtype=torch.bfloat16):
				samples = sampler_fn(
					model=model,
					latents=z,
					encoder_hidden_states=encoder_hidden_states,
					pooled_projections=pooled_projections,
					null_encoder_hidden_states=null_encoder_hidden_states.expand(b, -1, -1),
					null_pooled_projections=null_pooled_projections.expand(b, -1),
					**sampler_arguments,
				).float()

			# Decode the samples
			images = decode_latents(samples)

			# Prompt adherence
			clip_scores.extend(
				clip_scorer(images, captions).detach().cpu().numpy()
			)

			# Save samples
			for i, sample in enumerate(to_uint8(images)):
				index = i * world_size + rank + total
				Image.fromarray(sample).save(os.path.join(img_dir, f"{index:06d}.png"))
				gen_captions[f"{index:06d}.png"] = captions[i]
			total += global_batch_size

		# Save generated captions for this rank to a JSON file
		with open(os.path.join(eval_dir, f"gen_captions_{rank}.json"), "w") as f:
			json.dump(gen_captions, f)

	# ----------------------------------------------------------------------- #
	# Evaluation
	# ----------------------------------------------------------------------- #

	# Barrier so every rank has finished saving its samples before rank 0 reads them.
	if world_size > 1 and dist.is_initialized():
		dist.barrier()

	# Gather every rank's CLIP scores, so the mean covers all the samples
	if world_size > 1 and dist.is_initialized():
		gathered = [None] * world_size
		dist.all_gather_object(gathered, clip_scores)
		clip_scores = [score for part in gathered for score in part]

	# Calculate metrics (only on rank 0)
	if rank == 0 and compute_metrics:
		results = {
			"step": int(step),
			"weights": weights,
			"clip_score": float(np.mean(clip_scores)),
			"num_generated_images": int(total_samples),
			"reference": "real images",
		}

		# FID against the real images of the same split. Off by default because a few
		# hundred samples cannot support a 2048 dimensional covariance, so the number is
		# only meaningful at num_fid_samples in the tens of thousands.
		if compute_fid:
			print("Computing Evaluation Metrics")
			evaluator = Evaluator(device)

			# The real images, centre cropped and resized as the latents were
			ref_npz = os.path.join(eval_dir, "real.npz")
			np.savez(ref_npz, arr_0=np.stack([
				np.asarray(center_square(
					Image.open(os.path.join(real_image_dir, f)).convert("RGB")
				).resize((resolution, resolution), Image.LANCZOS))
				for f in tqdm(sorted(os.listdir(real_image_dir)))
			]))
			sample_npz = save_image_folder_as_npz(
				img_dir, os.path.join(eval_dir, "samples.npz")
			)

			ref_acts = evaluator.read_activations(ref_npz)
			ref_stats, ref_stats_spatial = evaluator.read_statistics(ref_npz, ref_acts)
			sample_acts = evaluator.read_activations(sample_npz)
			sample_stats, sample_stats_spatial = evaluator.read_statistics(
				sample_npz, sample_acts
			)

			prec, recall = evaluator.compute_prec_recall(ref_acts[0], sample_acts[0])
			results["fid"] = float(sample_stats.frechet_distance(ref_stats))
			results["sfid"] = float(
				sample_stats_spatial.frechet_distance(ref_stats_spatial)
			)
			results["inception_score"] = float(
				evaluator.compute_inception_score(sample_acts[0])
			)
			results["precision"] = float(prec)
			results["recall"] = float(recall)
			results["num_real_images"] = int(ref_acts[0].shape[0])

			# The .png samples are kept, the intermediate archives are not
			os.remove(ref_npz)
			os.remove(sample_npz)

		# Sampler settings, so a row in the sweep is self describing
		for key in sampler_arguments:
			results[key] = sampler_arguments[key]

		# Logging
		print("-" * 50)
		print("Evaluation Results")
		print("-" * 50)
		print(f"NFE: {sampler_arguments.get('num_steps')}")
		print(f"CLIP Score: {results['clip_score']:.4f}")
		if compute_fid:
			print(f"FID: {results['fid']:.2f}")
			print(f"sFID: {results['sfid']:.2f}")
			print(f"Inception Score: {results['inception_score']:.2f}")
			print(f"Precision: {results['precision']:.4f}")
			print(f"Recall: {results['recall']:.4f}")

		# Save results
		metrics_file = os.path.join(eval_dir, "metrics.json")
		with open(metrics_file, "w") as f:
			json.dump(results, f, indent=4)
		print(f"Metrics saved to {metrics_file}")

	# Barrier so every rank has finished computing metrics before exiting.
	if world_size > 1 and dist.is_initialized():
		dist.barrier()

	# The sweep calls main() per config in one process, so the model has to go.
	del model, vae
	torch.cuda.empty_cache()
