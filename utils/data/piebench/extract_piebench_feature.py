"""
Turns the 700 PIE-Bench source images and their prompts into the latents and SD3 text
features read by the PIE-Bench evaluation.

It writes, under <feature_dir>/, the folder layout of <data_dir>/annotation_images/:
- <category folders>/<key>.npy holds the 512 latent and both prompts, without brackets.
- The same file holds the SD3 text embeddings of both prompts.
- empty_context.npz at the top level holds the embedding of the empty prompt.

The official PIE-Bench folder in <data_dir> is only read.

Reference: utils/data/mscoco/extract_mscoco_sd3_feature.py, for the encoding
Reference: https://github.com/cure-lab/PnPInversion, data/mapping_file.json
"""
# Importing Libraries
import numpy as np
from PIL import Image

import torch
from diffusers import AutoencoderKL, StableDiffusion3Pipeline

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
warnings.filterwarnings("ignore")
import json
from tqdm import tqdm


# Main function
@torch.no_grad()
def main(
	data_dir: str,
	feature_dir: str,
	sd3_model: str,
	max_sequence_length: int,
	batch_size: int,
	device: str,
) -> None:
	"""
	Encodes every PIE-Bench source image with its source and target prompts.

	Reference: https://github.com/cure-lab/PnPInversion, data/mapping_file.json

	Args:
		data_dir (str): Official PIE-Bench folder, with mapping_file.json and images.
		feature_dir (str): Root of the features.
		sd3_model (str): Local SD3 checkpoint.
		max_sequence_length (int): T5 token length.
		batch_size (int): Records per encoder call.
		device (str): Device to run on.
	"""
	# Basics
	device = torch.device(device)
	image_dir = os.path.join(data_dir, "annotation_images")
	os.makedirs(feature_dir, exist_ok=True)

	# Records in order of key
	with open(os.path.join(data_dir, "mapping_file.json"), "r") as f:
		mapping = json.load(f)
	keys = sorted(mapping.keys())
	print ("Number of records:", len(keys))

	# Load the SD3 VAE
	print ("Loading the SD3 VAE")
	vae = AutoencoderKL.from_pretrained(
		sd3_model, subfolder="vae", torch_dtype=torch.float32
	).to(device)
	vae.eval()

	# Load SD3's text encoders through the pipeline, without the transformer and VAE
	print ("Loading the SD3 text encoders")
	pipe = StableDiffusion3Pipeline.from_pretrained(
		sd3_model, transformer=None, vae=None, torch_dtype=torch.float16
	).to(device)

	# Null embedding for classifier-free guidance, never written over
	empty_path = os.path.join(feature_dir, "empty_context.npz")
	if not os.path.exists(empty_path):
		empty_embeds, _, empty_pooled, _ = pipe.encode_prompt(
			prompt="", prompt_2="", prompt_3="",
			device=device, num_images_per_prompt=1,
			do_classifier_free_guidance=False,
			max_sequence_length=max_sequence_length,
		)
		np.savez(
			empty_path,
			encoder_hidden_states=empty_embeds[0].cpu().numpy().astype(np.float16),
			pooled_projections=empty_pooled[0].cpu().numpy().astype(np.float16),
		)

	# Records whose feature file is written are skipped
	for start in tqdm(range(0, len(keys), batch_size), desc="Extracting"):
		# Records of this batch still to write
		batch_keys, feature_paths = [], []
		for key in keys[start:start + batch_size]:
			stem = os.path.splitext(mapping[key]["image_path"])[0]
			feature_path = os.path.join(feature_dir, stem + ".npy")
			if not os.path.exists(feature_path):
				batch_keys.append(key)
				feature_paths.append(feature_path)
		if not batch_keys:
			continue

		# Images and prompts without brackets
		images, source_prompts, target_prompts = [], [], []
		for key in batch_keys:
			item = mapping[key]
			image = Image.open(os.path.join(image_dir, item["image_path"]))
			images.append(np.array(image.convert("RGB"), dtype=np.float32))
			source_prompt = item["original_prompt"].replace("[", "").replace("]", "")
			target_prompt = item["editing_prompt"].replace("[", "").replace("]", "")
			source_prompts.append(source_prompt)
			target_prompts.append(target_prompt)
		images = np.stack(images)

		# Assertions
		assert images.shape[1:] == (512, 512, 3), \
			f"PIE-Bench images are 512 by 512, got {images.shape}"

		# Text embeddings, the source prompts first and then the target prompts
		prompts = source_prompts + target_prompts
		prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
			prompt=prompts, prompt_2=prompts, prompt_3=prompts,
			device=device, num_images_per_prompt=1,
			do_classifier_free_guidance=False,
			max_sequence_length=max_sequence_length,
		)
		prompt_embeds = prompt_embeds.cpu().numpy().astype(np.float16)
		pooled_embeds = pooled_embeds.cpu().numpy().astype(np.float16)

		# Latents, the VAE posterior mean with SD3's shift and scale
		pixels = torch.from_numpy(images).permute(0, 3, 1, 2).to(device)
		pixels = pixels / 127.5 - 1.0
		posterior = vae.encode(pixels).latent_dist
		latents = (posterior.mean - vae.config.shift_factor) * vae.config.scaling_factor
		latents = latents.cpu().numpy().astype(np.float32)

		# One feature file per record, in the folder of its image
		count = len(batch_keys)
		for i, feature_path in enumerate(feature_paths):
			os.makedirs(os.path.dirname(feature_path), exist_ok=True)
			np.save(feature_path, {
				"latent": latents[i],
				"source_prompt": source_prompts[i],
				"target_prompt": target_prompts[i],
				"source_encoder_hidden_states": prompt_embeds[i],
				"source_pooled_projections": pooled_embeds[i],
				"target_encoder_hidden_states": prompt_embeds[count + i],
				"target_pooled_projections": pooled_embeds[count + i],
			})

	# Feature files on disk
	written = 0
	for _, _, filenames in os.walk(feature_dir):
		for filename in filenames:
			if filename.endswith(".npy"):
				written += 1

	# Assertions
	assert written == len(keys), \
		f"Found {written} feature files for {len(keys)} records"

	print ("Records written:", written)
	print ("Saved to:", feature_dir)


# Main Execution
if __name__ == "__main__":
	# Four images at 512 fit beside T5, as in the COCO extractor
	main(
		data_dir="datasets/piebench",
		feature_dir="datasets/piebench_sd3",
		sd3_model="checkpoints/pretrained_models/stable-diffusion-3-medium-diffusers",
		max_sequence_length=256,
		batch_size=4,
		device="cuda:0",
	)
