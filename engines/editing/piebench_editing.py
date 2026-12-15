# Importing Libraries
import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler

import os, sys, copy, json, time, yaml
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from engines.training.core.functions import load_model
from engines.training.sd3_evaluate import load_trainable_weights
from models.rf_inversion import rf_invert, rf_generate
from utils.criteria.pnpinversion.evaluate import calculate_metric, mask_decode
from utils.criteria.pnpinversion.matrics_calculator import MetricsCalculator
from utils.scripts.generalization import update_config_for_generalization


def average_velocity(
	model: torch.nn.Module,
	z: torch.Tensor,
	t: torch.Tensor,
	h: torch.Tensor,
	encoder_hidden_states: torch.Tensor,
	pooled_projections: torch.Tensor,
	null_encoder_hidden_states: torch.Tensor,
	null_pooled_projections: torch.Tensor,
	cfg_scale: float,
	w: torch.Tensor = None
) -> torch.Tensor:
	"""
	Reads the model's average velocity, with classifier-free guidance if requested.

	Args:
		model (torch.nn.Module): The MF_SD3 model.
		z (torch.Tensor): Latents of shape (B, C, H, W).
		t (torch.Tensor): Current time of shape (B,).
		h (torch.Tensor): Signed interval t minus r of shape (B,).
		encoder_hidden_states (torch.Tensor): Joint text embedding (B, L, 4096).
		pooled_projections (torch.Tensor): Pooled text embedding (B, 2048).
		null_encoder_hidden_states (torch.Tensor): Null joint embedding (B, L, 4096).
		null_pooled_projections (torch.Tensor): Null pooled embedding (B, 2048).
		cfg_scale (float): Classifier-free guidance scale.
		w (torch.Tensor): Guidance scale of shape (B,) read by a guidance-conditioned
			model. None for a model without a guidance embedding.

	Returns:
		torch.Tensor: Average velocity with the same shape as z.
	"""
	# Assertions
	assert w is None or cfg_scale == 1.0, \
		"A guidance-conditioned model takes w or cfg_scale above 1, not both"

	# Guidance on or off
	do_cfg = null_encoder_hidden_states is not None and cfg_scale > 1.0

	# Without guidance
	if not do_cfg:
		return model(
			z, t, h=h,
			encoder_hidden_states=encoder_hidden_states,
			pooled_projections=pooled_projections,
			w=w
		)

	# The conditional and the null branch run as one batch
	u_combined = model(
		torch.cat([z, z], dim=0),
		torch.cat([t, t], dim=0),
		h=torch.cat([h, h], dim=0),
		encoder_hidden_states=torch.cat(
			[encoder_hidden_states, null_encoder_hidden_states], dim=0
		),
		pooled_projections=torch.cat(
			[pooled_projections, null_pooled_projections], dim=0
		)
	)
	u_cond, u_uncond = u_combined.chunk(2, dim=0)

	return u_uncond + cfg_scale * (u_cond - u_uncond)


def load_sd3(name: str, device: torch.device) -> tuple:
	"""
	Loads a student with its EMA weights at its final step of 32K, or stock SD3.

	Args:
		name (str): sd3_stock, or a student such as jbifm_p1.
		device (torch.device): Device of the model.

	Returns:
		tuple: The model in eval mode, and whether it is a student.
	"""
	# Stock SD3
	entries = {"sd3_stock": ({
		"experiment_name": "sd3-stock",
		"checkpoints": {"resume_checkpoint_path": "stock", "weights": "model"},
	}, None)}

	# Students at their final step of 32K
	exclude = [
		"interval_embedder.h_embedder.linear_1",
		"interval_embedder.h_embedder.linear_2",
		"guidance_embedder.linear_1", "guidance_embedder.linear_2",
	]
	final_step = 32000
	for kind in ("mf", "bifm", "jbifm"):
		for weighting in ("p0.5", "p0.75", "p1"):
			# LoRA settings
			run = f"{kind}-{weighting}"
			lora = {
				"lora_rank": 256, "lora_alpha": 256, "guidance_embed": True,
				"lora_exclude_modules": exclude,
			}

			# Entry
			checkpoint = f"checkpoints/sd3/{weighting}/{kind}_{final_step:07d}.pt"
			entries[f"{kind}_{weighting}"] = ({
				"experiment_name": run, "model": {"model_arguments": lora},
				"checkpoints": {"resume_checkpoint_path": checkpoint},
			}, final_step)

	# Config
	entry, step = entries[name]
	base = yaml.load(
		open("configs/eval/piebench/piebench.yaml"), Loader=yaml.FullLoader
	)
	params = update_config_for_generalization(base, {"e": copy.deepcopy(entry)})[0]
	arguments = copy.deepcopy(params["model"]["model_arguments"])
	path = params["checkpoints"]["resume_checkpoint_path"]

	# Model
	model_name = params["model"]["model_name"]
	model = load_model(model_name=model_name, model_arguments=arguments).to(device)

	# EMA weights for a student
	student = step is not None
	if student:
		loaded = load_trainable_weights(model, path, "ema")
		assert loaded == step and arguments["guidance_embed"], (loaded, arguments)
	else:
		assert path == "stock" and not arguments["guidance_embed"], arguments
		assert arguments["interval_init"] == "zero", arguments

	return model.eval(), student


def main(args: dict) -> None:
	"""
	Edits PIE-Bench records with SD3 students or stock SD3, and scores each edit.

	Args:
		args (dict): Output folder, model names, runs, record selection, datasets
			folder, batch size and noise seed.

	Returns:
		None: Each run's json and edited images are saved in the output folder.
	"""
	# ----------------------------------------------------------------------- #
	# Parameters
	# ----------------------------------------------------------------------- #

	# Basic
	out_dir = args.get("out_dir")
	names = args.get("names")
	runs = args.get("runs")
	selection = args.get("selection")
	data_dir = args.get("data_dir")
	batch_size = args.get("batch_size")
	seed_base = args.get("seed_base")

	# Paths and device
	pretrained = "checkpoints/pretrained_models"
	sd3_dir = f"{pretrained}/stable-diffusion-3-medium-diffusers"
	device = torch.device("cuda:0")

	# PIE-Bench metrics
	metrics = [
		"psnr", "structure_distance", "psnr_unedit_part", "lpips_unedit_part",
		"mse_unedit_part", "ssim_unedit_part", "clip_similarity_source_image",
		"clip_similarity_target_image", "clip_similarity_target_image_edit_part",
	]

	# Text embeddings of the edit prompt
	fields = ["target_encoder_hidden_states", "target_pooled_projections"]

	# PIE-Bench runs only through RF-Inversion
	for spec in runs:
		assert spec[0] == "rf", f"PIE-Bench without RF-Inversion is disabled: {spec}"

	# GPU memory cap and output folder
	torch.cuda.set_per_process_memory_fraction(0.9, device)
	os.makedirs(out_dir, exist_ok=True)

	# ----------------------------------------------------------------------- #
	# Records
	# ----------------------------------------------------------------------- #

	# PIE-Bench annotations
	mapping = json.load(open(f"{data_dir}/piebench/mapping_file.json"))
	keys = sorted(mapping)
	assert len(keys) == 700, len(keys)

	# Kind of selection
	kind, _, choice = selection.partition(":")
	assert kind in ("all", "shard", "category", "keys"), selection

	# Records to run
	if kind == "shard":
		# Every M-th record from the K-th
		shard, shards = [int(number) for number in choice.split(":")]
		records = keys[shard::shards]
	elif kind == "category":
		# Records by editing type
		by_type = {}
		for key in keys:
			category = mapping[key]["image_path"].split("/")[0]
			by_type.setdefault(category, []).append(key)

		# The I-th and J-th record of each type
		positions = [int(number) for number in choice.split(",")]
		records = [
			by_type[category][position]
			for position in positions
			for category in sorted(by_type)
		]
	elif kind == "keys":
		# Records by key
		records = choice.split(",")
		assert set(records) <= set(keys), records
	else:
		# All records
		records = keys

	# ----------------------------------------------------------------------- #
	# Prompts, VAE, Scheduler and Metrics
	# ----------------------------------------------------------------------- #

	# Empty prompt
	empty = np.load(f"{data_dir}/piebench_sd3/empty_context.npz")
	empty_joint = torch.from_numpy(empty["encoder_hidden_states"]).float()[None]
	empty_pooled = torch.from_numpy(empty["pooled_projections"]).float()[None]

	# VAE
	vae = AutoencoderKL.from_pretrained(sd3_dir, subfolder="vae").to(device).eval()
	vae_scale, vae_shift = vae.config.scaling_factor, vae.config.shift_factor

	# Scheduler with SD3's shift 3
	scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
		sd3_dir, subfolder="scheduler"
	)
	assert scheduler.config.shift == 3.0 and not scheduler.config.use_dynamic_shifting

	# Set the repo's utils aside
	repo_utils = {}
	for module in list(sys.modules):
		if module == "utils" or module.startswith("utils."):
			repo_utils[module] = sys.modules.pop(module)

	# Metrics
	calculator = MetricsCalculator(device)

	# Utils that DINO imported
	dino_utils = []
	for module in sys.modules:
		if module == "utils" or module.startswith("utils."):
			dino_utils.append(module)

	# Drop them
	for module in dino_utils:
		del sys.modules[module]

	# Bring the repo's utils back
	sys.modules.update(repo_utils)

	# ----------------------------------------------------------------------- #
	# Editing
	# ----------------------------------------------------------------------- #

	# Every model
	for name in names:
		# Model
		model, student = load_sd3(name, device)

		# Every run of the model
		for spec in runs:
			# RF-Inversion settings
			method, num_steps = spec[0], int(spec[1])
			gamma, eta, stop = float(spec[2]), float(spec[3]), float(spec[4])
			settings = {"grid": "matched", "gamma": gamma, "eta": eta, "stop": stop}
			run_name = (
				f"{name}-T={num_steps}-grid=matched-gamma={gamma}-eta={eta}"
				f"-stop={stop}-seed={seed_base}"
			)

			# Skip a finished run
			path = os.path.join(out_dir, f"{run_name}.json")
			if os.path.exists(path):
				continue

			# Grid from 1 with SD3's shift and a final 0
			sigmas = np.linspace(1.0, 1 / num_steps, num_steps)
			scheduler.set_timesteps(sigmas=sigmas, device=device)
			sigmas = scheduler.sigmas.float().to(device)
			assert len(sigmas) == num_steps + 1 and float(sigmas[-1]) == 0.0

			# Timer and scores
			started = time.time()
			per_image = []

			# Batches of records
			for start in range(0, len(records), batch_size):
				# Batch
				batch_keys = records[start:start + batch_size]
				count = len(batch_keys)

				# Records, latents, noise and prompts of the batch
				batch_records, y_0, y_1, prompts = [], [], [], [[], []]
				for key in batch_keys:
					# Record
					annotation = mapping[key]
					stem = os.path.splitext(annotation["image_path"])[0]
					feature_path = f"{data_dir}/piebench_sd3/{stem}.npy"
					feature = np.load(feature_path, allow_pickle=True).item()

					# Prompts without the brackets around the edited words
					source_prompt = annotation["original_prompt"].replace("[", "")
					source_prompt = source_prompt.replace("]", "")
					target_prompt = annotation["editing_prompt"].replace("[", "")
					target_prompt = target_prompt.replace("]", "")
					assert feature["target_prompt"] == target_prompt, target_prompt

					# Source image and the mask of the edited region
					mask = mask_decode(annotation["mask"])[:, :, np.newaxis]
					mask = mask.repeat([3], axis=2)
					image_name = annotation["image_path"]
					image_path = f"{data_dir}/piebench/annotation_images/{image_name}"
					image = np.array(Image.open(image_path))
					record = (key, image, mask, source_prompt, target_prompt)
					batch_records.append(record)

					# Latent
					latent = torch.from_numpy(feature["latent"]).float()[None]
					latent = latent.to(device)
					y_0.append(latent)

					# Text embeddings
					for store, field in zip(prompts, fields):
						store.append(torch.from_numpy(feature[field]).float()[None])

					# Noise of the record
					seed = seed_base + keys.index(key)
					generator = torch.Generator(device=device).manual_seed(seed)
					shape = latent.shape
					y_1.append(torch.randn(shape, generator=generator, device=device))

				# Batch tensors
				y_0, y_1 = torch.cat(y_0), torch.cat(y_1)
				target_joint, target_pooled = [
					torch.cat(store).to(device) for store in prompts
				]
				batch_joint = empty_joint.repeat(count, 1, 1).to(device)
				batch_pooled = empty_pooled.repeat(count, 1).to(device)
				ones = torch.ones(count, device=device)

				# Guidance of the edit prompt
				if student:
					edit_w, cfg = 4.0 * ones, 1.0
				else:
					edit_w, cfg = None, 4.0

				# Velocity with the edit prompt
				edit_velocity = lambda z, t, h: average_velocity(
					model, z, t, h, target_joint, target_pooled, batch_joint,
					batch_pooled, cfg, edit_w,
				)

				# Edit in bfloat16
				with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
					# Guidance at inversion
					if student:
						inversion_w = ones
					else:
						inversion_w = None

					# Velocity with the empty prompt
					invert_velocity = lambda z, t, h: average_velocity(
						model, z, t, h, batch_joint, batch_pooled, None, None, 1.0,
						inversion_w,
					)

					# Invert and generate
					latents = rf_invert(invert_velocity, y_0, y_1, sigmas, gamma, 0)
					stop_index = min(int(stop * num_steps), num_steps)
					latents = rf_generate(
						edit_velocity, latents, y_0, sigmas, eta, 0, stop_index
					)

					# Decode
					decoded = vae.decode(latents / vae_scale + vae_shift).sample

				# Images in 8 bits
				decoded = ((decoded.float().clamp(-1, 1) + 1) * 127.5).round().byte()
				decoded = decoded.permute(0, 2, 3, 1).cpu().numpy()

				# Every record of the batch
				for record, edited in zip(batch_records, decoded):
					# Scores
					key, image, mask, source_prompt, target_prompt = record
					scores = {"key": key}
					for metric in metrics:
						scores[metric] = float(calculate_metric(
							calculator, metric, image, edited, mask, mask,
							source_prompt, target_prompt,
						))
					per_image.append(scores)

					# Image
					folder = os.path.join(out_dir, "images", run_name)
					os.makedirs(folder, exist_ok=True)
					Image.fromarray(edited).save(os.path.join(folder, f"{key}.png"))

			# Summary
			row = {"label": name, "method": method, "T_steps": num_steps, **settings}
			row["records"] = len(per_image)
			row["minutes"] = round((time.time() - started) / 60, 1)
			for metric in metrics:
				values = [scores[metric] for scores in per_image]
				row[metric] = float(np.nanmean(values))

			# Save
			summary = {"summary": row, "per_image": per_image}
			json.dump(summary, open(path, "x"), indent="\t")
			print ("RESULT", json.dumps(row), flush=True)

		# Free
		del model
		torch.cuda.empty_cache()

	# Done
	print ("ALL DONE", flush=True)


# Main Execution
if __name__ == "__main__":
	# Arguments: output folder, models, runs, records, datasets, batch and seed
	args = {
		"out_dir": sys.argv[1],
		"names": sys.argv[2].split(","),
		"runs": [spec.split(":") for spec in sys.argv[3].split(",")],
		"selection": sys.argv[4],
		"data_dir": sys.argv[5],
		"batch_size": int(sys.argv[6]),
		"seed_base": int(sys.argv[7]),
	}
	main(args)
