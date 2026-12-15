# Importing Libraries
import io, os, sys, json
import numpy as np
import lmdb
from PIL import Image, ImageFilter
import torch
from diffusers import AutoencoderKL, StableDiffusion3Pipeline


def main(args: dict) -> None:
	"""
	Makes the stroke inputs from the 300 LSUN validation images of each set.

	Each image is resized to a shorter side of 256 and center cropped. Its stroke
	painting is a median filter of size 23 followed by an adaptive palette of 6
	colors. The stroke latents are VAE posterior means of the stroke upsampled to
	512 px.

	Args:
		args (dict): LSUN folder and the output folder.

	Returns:
		None: Real and stroke images, stroke latents, keys and the prompt embedding
			are saved in a new folder per set.
	"""
	# ----------------------------------------------------------------------- #
	# Parameters and Models
	# ----------------------------------------------------------------------- #

	# Basic
	lsun = args.get("lsun")
	root = args.get("root")

	# Paths and device
	pretrained = "checkpoints/pretrained_models"
	sd3_dir = f"{pretrained}/stable-diffusion-3-medium-diffusers"
	device = torch.device("cuda:0")

	# LSUN sets and their prompts
	sets = {
		"bedroom": (
			"bedroom_zip/bedroom_val_lmdb", "photo-realistic picture of a bedroom"
		),
		"church": (
			"church_outdoor_zip/church_outdoor_val_lmdb",
			"photo-realistic picture of a church",
		),
	}

	# VAE and text encoders
	vae = AutoencoderKL.from_pretrained(sd3_dir, subfolder="vae").to(device).eval()
	pipe = StableDiffusion3Pipeline.from_pretrained(
		sd3_dir, transformer=None, vae=None, torch_dtype=torch.float16
	).to(device)

	# ----------------------------------------------------------------------- #
	# Stroke Inputs
	# ----------------------------------------------------------------------- #

	# Every LSUN set
	for name, (lmdb_dir, prompt) in sets.items():
		# Output folders, new
		set_dir = f"{root}/{name}"
		os.makedirs(f"{set_dir}/real", exist_ok=False)
		os.makedirs(f"{set_dir}/stroke", exist_ok=False)

		# Images in key order
		path = f"{lsun}/{lmdb_dir}"
		database = lmdb.open(path, readonly=True, lock=False, readahead=False)
		with database.begin() as transaction:
			records = sorted(transaction.cursor(), key=lambda record: record[0])
		assert len(records) == 300, len(records)

		# Latents at 512 px
		latents = []
		for index, (key, value) in enumerate(records):
			# Shorter side to 256, center crop
			image = Image.open(io.BytesIO(value)).convert("RGB")
			scale = 256 / min(image.size)
			size = (round(image.size[0] * scale), round(image.size[1] * scale))
			image = image.resize(size, Image.BICUBIC)
			left, top = (image.size[0] - 256) // 2, (image.size[1] - 256) // 2
			image = image.crop((left, top, left + 256, top + 256))
			assert image.size == (256, 256)

			# Stroke painting
			stroke = image.filter(ImageFilter.MedianFilter(23))
			stroke = stroke.convert("P", palette=Image.ADAPTIVE, colors=6)
			stroke = stroke.convert("RGB")

			# Save the image and its stroke painting
			image.save(f"{set_dir}/real/{index:03d}.png")
			stroke.save(f"{set_dir}/stroke/{index:03d}.png")

			# Stroke upsampled
			pixels = stroke.resize((512, 512), Image.BICUBIC)
			pixels = np.array(pixels)
			pixels = torch.from_numpy(pixels).float().permute(2, 0, 1)[None]
			pixels = pixels / 127.5 - 1

			# VAE posterior mean
			with torch.no_grad():
				mean = vae.encode(pixels.to(device)).latent_dist.mean

			# Scaled latent
			latent = (mean - vae.config.shift_factor) * vae.config.scaling_factor
			latents.append(latent[0].cpu().numpy())

		# Save the latents and keys
		assert np.stack(latents).shape == (300, 16, 64, 64)
		np.save(f"{set_dir}/stroke_latents.npy", np.stack(latents))
		keys = [key.decode() for key, _ in records]
		json.dump(keys, open(f"{set_dir}/keys.json", "x"))

		# Prompt embedding
		with torch.no_grad():
			joint, _, pooled, _ = pipe.encode_prompt(
				prompt=prompt, prompt_2=prompt, prompt_3=prompt, device=device,
				num_images_per_prompt=1, do_classifier_free_guidance=False,
				max_sequence_length=256,
			)
		assert joint.shape == (1, 333, 4096) and pooled.shape == (1, 2048), joint.shape

		# Save the prompt embedding
		np.savez(
			f"{set_dir}/prompt.npz",
			encoder_hidden_states=joint[0].float().cpu().numpy(),
			pooled_projections=pooled[0].float().cpu().numpy(), prompt=prompt,
		)

		# Log
		print (name, len(records), "images", flush=True)

	# Empty prompt, the negative prompt of SD3-Medium's CFG
	with torch.no_grad():
		empty_joint, _, empty_pooled, _ = pipe.encode_prompt(
			prompt="", prompt_2="", prompt_3="", device=device,
			num_images_per_prompt=1, do_classifier_free_guidance=False,
			max_sequence_length=256,
		)

	# Save the empty prompt
	empty_path = f"{root}/empty_context.npz"
	assert not os.path.exists(empty_path), f"Exists: {empty_path}"
	np.savez(
		empty_path,
		encoder_hidden_states=empty_joint[0].cpu().numpy().astype(np.float16),
		pooled_projections=empty_pooled[0].cpu().numpy().astype(np.float16),
	)


# Main Execution
if __name__ == "__main__":
	# Arguments: LSUN folder and output folder
	args = {
		"lsun": sys.argv[1],
		"root": sys.argv[2],
	}
	main(args)
