# Importing Libraries
import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKL, FlowMatchEulerDiscreteScheduler
from diffusers import StableDiffusion3Pipeline

import os, sys, json, time
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
from models.rf_inversion import rf_invert, rf_generate
from engines.editing.piebench_editing import average_velocity, load_sd3


def main(args: dict) -> None:
	"""
	Turns the 600 LSUN strokes into images with a student and RF-Inversion.

	Args:
		args (dict): Student, number of steps and the output folder.

	Returns:
		None: The images and l2.json are saved in the output folder.
	"""
	# ----------------------------------------------------------------------- #
	# Parameters
	# ----------------------------------------------------------------------- #

	# Basic
	name_model = args.get("name_model")
	n_steps = args.get("n_steps")
	out_dir = args.get("out_dir")

	# Paths and device
	pretrained = "checkpoints/pretrained_models"
	sd3_dir = f"{pretrained}/stable-diffusion-3-medium-diffusers"
	strokes_dir = "samples/sd3/stroke_to_image/data"
	device = torch.device("cuda:0")

	# Resolution and batch
	resolution, batch_size = 512, 8

	# RF-Inversion setting of the paper
	starts = {4: 0, 8: 1, 16: 2}
	assert n_steps in starts, f"Steps must be 4, 8 or 16, not {n_steps}"
	gamma, eta = 0.5, 0.9
	start_step = starts[n_steps]
	tau = start_step + 1

	# Output folder
	image_dir = f"{out_dir}/images"
	l2_path = f"{out_dir}/l2.json"
	assert not os.path.exists(l2_path), f"Exists: {l2_path}"
	os.makedirs(image_dir, exist_ok=True)

	# The 600 LSUN strokes
	inputs = []
	for kind in ("bedroom", "church"):
		for index in range(300):
			inputs.append({
				"name": f"stroke_{kind}_{index:03d}", "set": kind,
				"source": f"{strokes_dir}/{kind}/stroke/{index:03d}.png",
				"target": f"photo-realistic picture of a {kind}",
			})

	# ----------------------------------------------------------------------- #
	# Prompt Embeddings
	# ----------------------------------------------------------------------- #

	# Prompts and the text encoders
	prompts = sorted({""} | {item["target"] for item in inputs})
	pipe = StableDiffusion3Pipeline.from_pretrained(
		sd3_dir, transformer=None, vae=None, torch_dtype=torch.float16
	).to(device)

	# Prompt embeddings
	embeds = {}
	with torch.no_grad():
		for prompt in prompts:
			joint, _, pooled, _ = pipe.encode_prompt(
				prompt=prompt, prompt_2=prompt, prompt_3=prompt, device=device,
				num_images_per_prompt=1, do_classifier_free_guidance=False,
				max_sequence_length=256,
			)
			embeds[prompt] = (joint[0].float(), pooled[0].float())

	# Free the text encoders
	del pipe
	torch.cuda.empty_cache()

	# ----------------------------------------------------------------------- #
	# Models
	# ----------------------------------------------------------------------- #

	# Student
	model, student = load_sd3(name_model, device)
	assert student, name_model

	# VAE
	vae = AutoencoderKL.from_pretrained(sd3_dir, subfolder="vae").to(device).eval()
	vae_scale, vae_shift = vae.config.scaling_factor, vae.config.shift_factor

	# Scheduler with SD3's shift 3
	scheduler = FlowMatchEulerDiscreteScheduler.from_pretrained(
		sd3_dir, subfolder="scheduler"
	)
	assert scheduler.config.shift == 3.0 and not scheduler.config.use_dynamic_shifting

	# Grid from 1 with SD3's shift and a final 0
	sigmas = np.linspace(1.0, 1 / n_steps, n_steps)
	scheduler.set_timesteps(sigmas=sigmas, device=device)
	sigmas = scheduler.sigmas.float().to(device)
	assert len(sigmas) == n_steps + 1 and float(sigmas[-1]) == 0.0

	# ----------------------------------------------------------------------- #
	# Inputs
	# ----------------------------------------------------------------------- #

	# Latents, noise and strokes of the inputs
	source_latents, noises, strokes = [], [], []
	for index, item in enumerate(inputs):
		# Source at 512, center cropped
		image = Image.open(item["source"]).convert("RGB")
		side = min(image.size)
		left, top = (image.size[0] - side) // 2, (image.size[1] - side) // 2
		image = image.crop((left, top, left + side, top + side))
		image = image.resize((resolution, resolution), Image.BICUBIC)

		# Latent, the posterior mean
		pixels = torch.from_numpy(np.array(image)).float().permute(2, 0, 1)[None]
		pixels = pixels.to(device) / 127.5 - 1
		with torch.no_grad():
			mean = vae.encode(pixels).latent_dist.mean
		source_latents.append(((mean - vae_shift) * vae_scale).float())

		# Noise of the input index
		generator = torch.Generator(device=device).manual_seed(index)
		shape = source_latents[-1].shape
		noises.append(torch.randn(shape, generator=generator, device=device))

		# Stroke at 256
		stroke = Image.open(item["source"]).convert("RGB")
		strokes.append(np.array(stroke.resize((256, 256), Image.BICUBIC)))

	# Stacked latents and noise, and the empty prompt
	source_latents, noises = torch.cat(source_latents), torch.cat(noises)
	empty_joint, empty_pooled = embeds[""]

	# ----------------------------------------------------------------------- #
	# Stroke-to-Image
	# ----------------------------------------------------------------------- #

	# Timer and rows
	started = time.time()
	rows = []

	# Batches
	for start in range(0, len(inputs), batch_size):
		# Batch
		indices = list(range(start, min(start + batch_size, len(inputs))))
		count = len(indices)
		y_0, y_1 = source_latents[indices], noises[indices]

		# Prompts of the batch
		targets = [inputs[index]["target"] for index in indices]
		joint = torch.stack([embeds[target][0] for target in targets])
		pooled = torch.stack([embeds[target][1] for target in targets])
		null_joint = empty_joint[None].repeat(count, 1, 1)
		null_pooled = empty_pooled[None].repeat(count, 1)
		ones = torch.ones(count, device=device)

		# Velocities to invert at w 1 and to generate at w 4
		invert_velocity = lambda z, t, h: average_velocity(
			model, z, t, h, null_joint, null_pooled, None, None, 1.0, ones
		)
		task_velocity = lambda z, t, h: average_velocity(
			model, z, t, h, joint, pooled, null_joint, null_pooled, 1.0, 4.0 * ones
		)

		# Edit in bfloat16
		with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
			# Invert up to step s and generate from it
			latents = rf_invert(invert_velocity, y_0, y_1, sigmas, gamma, start_step)
			latents = rf_generate(
				task_velocity, latents, y_0, sigmas, eta, start_step, tau
			)

			# Decode
			decoded = vae.decode(latents / vae_scale + vae_shift).sample
			decoded = decoded.float().clamp(-1, 1)

		# Images in 8 bits
		outputs = ((decoded + 1) * 127.5).round().byte()
		outputs = outputs.permute(0, 2, 3, 1).cpu().numpy()

		# Stroke L2 and image per input
		for position, index in enumerate(indices):
			# Stroke L2 at 256
			edited = outputs[position]
			small = Image.fromarray(edited).resize((256, 256), Image.BICUBIC)
			small = np.array(small).astype(np.float64)
			l2 = (small - strokes[index].astype(np.float64)) / 255
			l2 = float(np.sqrt((l2 ** 2).sum()))

			# Image
			name = f"{inputs[index]['name']}.jpg"
			Image.fromarray(edited).save(f"{image_dir}/{name}", quality=90)

			# Row
			rows.append({"set": inputs[index]["set"], "image": name, "l2": l2})

	# Save
	json.dump(rows, open(l2_path, "x"), indent="\t")
	print ("saved", l2_path, f"in {time.time() - started:.1f}s", flush=True)


# Main Execution
if __name__ == "__main__":
	# Arguments: student, number of steps and the output folder
	args = {
		"name_model": sys.argv[1],
		"n_steps": int(sys.argv[2]),
		"out_dir": sys.argv[3],
	}
	main(args)
