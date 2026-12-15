# Importing Libraries
import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler

import os, sys, json, time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from models.rf_inversion import rf_invert, rf_generate
from engines.editing.piebench_editing import average_velocity, load_sd3


def main(args: dict) -> None:
	"""
	Turns the 600 LSUN strokes into images with SD3-Medium and RF-Inversion.

	Args:
		args (dict): Output folder.

	Returns:
		None: The 256 px images and l2.json are saved in the output folder.
	"""
	# ----------------------------------------------------------------------- #
	# Parameters
	# ----------------------------------------------------------------------- #

	# Basic
	out_dir = args.get("out_dir")

	# Latent resolution and batch
	resolution, batch_size = 512, 4

	# RF-Inversion setting of the paper
	num_steps, gamma, eta = 28, 0.5, 0.9
	start_step, tau = 3, 5

	# Paths and device
	pretrained = "checkpoints/pretrained_models"
	sd3_dir = f"{pretrained}/stable-diffusion-3-medium-diffusers"
	root = "samples/sd3/stroke_to_image/data"
	device = torch.device("cuda:0")

	# Output file
	l2_path = os.path.join(out_dir, "l2.json")
	assert not os.path.exists(l2_path), f"Exists: {l2_path}"

	# ----------------------------------------------------------------------- #
	# Models
	# ----------------------------------------------------------------------- #

	# Stock SD3
	model, student = load_sd3("sd3_stock", device)
	assert not student

	# VAE
	vae = AutoencoderKL.from_pretrained(sd3_dir, subfolder="vae").to(device).eval()
	vae_scale, vae_shift = vae.config.scaling_factor, vae.config.shift_factor

	# Scheduler with SD3's shift 3
	scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
		sd3_dir, subfolder="scheduler"
	)
	assert scheduler.config.shift == 3.0 and not scheduler.config.use_dynamic_shifting

	# Grid with SD3's shift and a final 0
	sigmas = np.linspace(1.0, 1 / num_steps, num_steps)
	scheduler.set_timesteps(sigmas=sigmas, device=device)
	sigmas = scheduler.sigmas.float().to(device)
	assert len(sigmas) == num_steps + 1 and float(sigmas[-1]) == 0.0

	# Empty prompt
	empty = np.load(f"{root}/empty_context.npz")

	# ----------------------------------------------------------------------- #
	# Stroke-to-Image
	# ----------------------------------------------------------------------- #

	# Timer and rows
	started = time.time()
	rows = []

	# Each LSUN set
	for dataset in ("bedroom", "church"):
		# Latents of the strokes at 512 px
		latents_np = np.load(f"{root}/{dataset}/stroke_latents.npy")
		side = resolution // 8
		assert latents_np.shape == (300, 16, side, side), latents_np.shape

		# Strokes at 256 px
		strokes = []
		for index in range(300):
			stroke = Image.open(f"{root}/{dataset}/stroke/{index:03d}.png")
			strokes.append(np.array(stroke))
		strokes = np.stack(strokes)

		# Task prompt
		prompt = np.load(f"{root}/{dataset}/prompt.npz")

		# Outputs
		outputs = []

		# Batches
		for start in range(0, 300, batch_size):
			# Batch
			y_0 = torch.from_numpy(latents_np[start:start + batch_size]).float()
			y_0 = y_0.to(device)
			count = len(y_0)
			zeros = torch.zeros(count, device=device)

			# Prompts
			joint = torch.from_numpy(prompt["encoder_hidden_states"]).float()
			pooled = torch.from_numpy(prompt["pooled_projections"]).float()
			empty_joint = torch.from_numpy(empty["encoder_hidden_states"]).float()
			empty_pooled = torch.from_numpy(empty["pooled_projections"]).float()
			joint = joint[None].repeat(count, 1, 1).to(device)
			pooled = pooled[None].repeat(count, 1).to(device)
			empty_joint = empty_joint[None].repeat(count, 1, 1).to(device)
			empty_pooled = empty_pooled[None].repeat(count, 1).to(device)

			# Noise of the image index
			y_1 = []
			for position in range(count):
				generator = torch.Generator(device=device).manual_seed(start + position)
				noise = torch.randn(y_0.shape[1:], generator=generator, device=device)
				y_1.append(noise[None])
			y_1 = torch.cat(y_1)

			# Velocities without an interval
			invert_velocity = lambda z, t, h: average_velocity(
				model, z, t, zeros, empty_joint, empty_pooled, None, None, 1.0, None
			)
			task_velocity = lambda z, t, h: average_velocity(
				model, z, t, zeros, joint, pooled, empty_joint, empty_pooled, 4.0, None
			)

			# Edit in bfloat16
			with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
				# Invert up to step s and generate from it
				latents = rf_invert(
					invert_velocity, y_0, y_1, sigmas, gamma, start_step
				)
				latents = rf_generate(
					task_velocity, latents, y_0, sigmas, eta, start_step, tau
				)

				# Decode
				decoded = vae.decode(latents / vae_scale + vae_shift).sample

			# Outputs in 8 bits
			decoded = ((decoded.float().clamp(-1, 1) + 1) * 127.5).round().byte()
			outputs += list(decoded.permute(0, 2, 3, 1).cpu().numpy())

		# Outputs at 256
		small = []
		for edited in outputs:
			small.append(Image.fromarray(edited).resize((256, 256), Image.BICUBIC))
		small = np.stack([np.array(image) for image in small])

		# Stroke L2 at 256 in [0, 1]
		l2 = ((small.astype(np.float64) - strokes.astype(np.float64)) / 255) ** 2
		l2 = np.sqrt(l2.reshape(len(small), -1).sum(axis=1))

		# Images at 256 and their rows
		os.makedirs(os.path.join(out_dir, "images", dataset), exist_ok=True)
		for index in range(len(small)):
			name = f"{dataset}/{index:03d}.png"
			Image.fromarray(small[index]).save(os.path.join(out_dir, "images", name))
			rows.append({"set": dataset, "image": name, "l2": float(l2[index])})

	# Save
	json.dump(rows, open(l2_path, "x"), indent="\t")
	print ("saved", l2_path, f"in {time.time() - started:.1f}s", flush=True)


# Main Execution
if __name__ == "__main__":
	# Arguments: output folder
	args = {"out_dir": sys.argv[1]}
	main(args)
