"""
Turns the 5,000 MS-COCO val2017 images and captions into the latents and text features
used to evaluate the SD3 runs.

It writes, under <output_dir>/dev/:
- text/<i>.npy holds the SD3 text embeddings and the caption.
- 512x512/<i>.npy holds the VAE latent.
- empty_context.npz at the top level holds the embedding of the empty prompt.

The split is named dev because SD3FeatureDataset reads only train and dev. Each
image keeps its first caption by annotation id.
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
from utils.data.sd3_features import center_square
from utils.data.sd3_features import encode_latents


# Main function
def main(
	image_dir: str,
	captions_path: str,
	output_dir: str,
	sd3_model: str,
	resolution: int,
	max_sequence_length: int,
	batch_size: int,
	seed: int,
	device: str,
) -> None:
	"""
	Encodes every val2017 image with its first caption.

	Args:
		image_dir (str): Folder of the val2017 images.
		captions_path (str): Path to captions_val2017.json.
		output_dir (str): Root of the features.
		sd3_model (str): Local SD3 checkpoint.
		resolution (int): Latent resolution.
		max_sequence_length (int): T5 token length.
		batch_size (int): Images per encoder call.
		seed (int): Seed of the VAE posterior sample.
		device (str): Device to run on.
	"""
	# Basics
	device = torch.device(device)

	# The VAE posterior is sampled, so a rerun without seeds gives different latents.
	torch.manual_seed(seed)

	# Output folders
	split_dir = os.path.join(output_dir, "dev")
	text_dir = os.path.join(split_dir, "text")
	latent_dir = os.path.join(split_dir, f"{resolution}x{resolution}")
	os.makedirs(text_dir, exist_ok=True)
	os.makedirs(latent_dir, exist_ok=True)

	# Images in order of id, each with its first caption by annotation id
	with open(captions_path, "r") as f:
		annotations = json.load(f)
	file_names = {image["id"]: image["file_name"] for image in annotations["images"]}
	captions = {}
	for annotation in sorted(annotations["annotations"], key=lambda a: a["id"]):
		captions.setdefault(annotation["image_id"], annotation["caption"].strip())
	image_ids = sorted(file_names)
	assert all(i in captions for i in image_ids), "Some images have no caption"
	print ("Number of images:", len(image_ids))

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
	empty_path = os.path.join(output_dir, "empty_context.npz")
	if not os.path.exists(empty_path):
		with torch.no_grad():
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

	# Images whose text and latent files are both written are skipped
	for start in tqdm(range(0, len(image_ids), batch_size), desc="Extracting"):
		indices = [
			i for i in range(start, min(start + batch_size, len(image_ids)))
			if not os.path.exists(os.path.join(text_dir, f"{i:07d}.npy"))
			or not os.path.exists(os.path.join(latent_dir, f"{i:07d}.npy"))
		]
		if not indices:
			continue

		# Images and captions
		images = []
		for i in indices:
			image = Image.open(os.path.join(image_dir, file_names[image_ids[i]]))
			image = center_square(image.convert("RGB"))
			images.append(image.resize((resolution, resolution), Image.LANCZOS))
		texts = [captions[image_ids[i]] for i in indices]

		# Text embeddings
		with torch.no_grad():
			prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
				prompt=texts, prompt_2=texts, prompt_3=texts,
				device=device, num_images_per_prompt=1,
				do_classifier_free_guidance=False,
				max_sequence_length=max_sequence_length,
			)
		prompt_embeds = prompt_embeds.cpu().numpy().astype(np.float16)
		pooled_embeds = pooled_embeds.cpu().numpy().astype(np.float16)

		# Latents in chunks the size of 4 images at 512, since T5 holds about 10 GB
		chunk = max(1, 4 * 512 * 512 // (resolution * resolution))
		latents = np.concatenate([
			encode_latents(images[j:j + chunk], vae, device)
			for j in range(0, len(images), chunk)
		])

		# One text file and one latent file per image, never written over
		for k, i in enumerate(indices):
			filename = f"{i:07d}.npy"
			latent_path = os.path.join(latent_dir, filename)
			if not os.path.exists(latent_path):
				np.save(latent_path, latents[k])
			text_path = os.path.join(text_dir, filename)
			if not os.path.exists(text_path):
				np.save(text_path, {
					"encoder_hidden_states": prompt_embeds[k],
					"pooled_projections": pooled_embeds[k],
					"caption": texts[k],
					"image": file_names[image_ids[i]],
				})

	# Logging
	print ("Images written:", len(os.listdir(text_dir)))
	print ("Saved to:", split_dir)


# Main Execution
if __name__ == "__main__":
	# COCO folder
	coco_dir = "datasets/mscoco"

	# Latents at 512 px
	main(
		image_dir=os.path.join(coco_dir, "val2017"),
		captions_path=os.path.join(coco_dir, "annotations/captions_val2017.json"),
		output_dir="datasets/mscoco_sd3",
		sd3_model="checkpoints/pretrained_models/stable-diffusion-3-medium-diffusers",
		resolution=512,
		max_sequence_length=256,
		batch_size=16,
		seed=0,
		device="cuda:0",
	)
