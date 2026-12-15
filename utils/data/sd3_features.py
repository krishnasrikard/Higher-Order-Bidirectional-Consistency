# Importing Libraries
import numpy as np
from PIL import Image

import torch
from diffusers import AutoencoderKL, StableDiffusion3Pipeline

import os, io
from concurrent.futures import Future, ThreadPoolExecutor


# Center Crop to a Square
def center_square(image: Image.Image) -> Image.Image:
	"""
	Crops to the centred square.

	Args:
		image (Image.Image): Source image.

	Returns:
		Image.Image: The centred square crop.
	"""
	width, height = image.size
	crop = min(width, height)
	left = (width - crop) // 2
	top = (height - crop) // 2

	return image.crop((left, top, left + crop, top + crop))


# Load an Image
def load_image(data: bytes, resolution: int) -> Image.Image:
	"""
	Decodes an image, crops the centred square and resizes it.

	Args:
		data (bytes): JPEG bytes.
		resolution (int): Output side length.

	Returns:
		Image.Image: The square image.
	"""
	image = center_square(Image.open(io.BytesIO(data)).convert("RGB"))
	return image.resize((resolution, resolution), Image.LANCZOS)


# Encode Images to SD3 Latents
@torch.no_grad()
def encode_latents(
	images: list,
	vae: AutoencoderKL,
	device: torch.device,
) -> np.ndarray:
	"""
	Encodes images to SD3 latents, with the SD3 shift and scale already applied.

	Args:
		images (list): PIL images, already cropped to the target resolution.
		vae (AutoencoderKL): SD3 VAE.
		device (torch.device): Device to run on.

	Returns:
		numpy.ndarray: Latents of shape (B, 16, H/8, W/8).
	"""
	# Scale pixels to [-1, 1]
	batch = np.stack([np.array(image, dtype=np.float32) for image in images])
	batch = torch.from_numpy(batch).permute(0, 3, 1, 2).to(device, torch.float32)
	batch = batch / 127.5 - 1.0

	# Encode, then apply the SD3 shift and scale
	posterior = vae.encode(batch).latent_dist
	latents = (posterior.sample() - vae.config.shift_factor) * vae.config.scaling_factor

	return latents.cpu().numpy().astype(np.float32)


# Save a Batch
def save_batch(
	batch: list,
	texts: list,
	prompt_embeds: np.ndarray,
	pooled_embeds: np.ndarray,
	latents: np.ndarray,
	text_dir: str,
	latent_dir: str,
) -> None:
	"""
	Saves one latent file and one text file per image, never written over. The text
	file goes last, so it marks the image as done.

	Args:
		batch (list): (index, image name, JPEG bytes) of each image.
		texts (list): Captions.
		prompt_embeds (numpy.ndarray): SD3 text embeddings.
		pooled_embeds (numpy.ndarray): SD3 pooled text embeddings.
		latents (numpy.ndarray): VAE latents.
		text_dir (str): Folder of the text files.
		latent_dir (str): Folder of the latent files.
	"""
	for i, (index, name, _) in enumerate(batch):
		filename = f"{index:07d}.npy"
		latent_path = os.path.join(latent_dir, filename)
		if not os.path.exists(latent_path):
			np.save(latent_path, latents[i])
		np.save(os.path.join(text_dir, filename), {
			"encoder_hidden_states": prompt_embeds[i],
			"pooled_projections": pooled_embeds[i],
			"caption": texts[i],
			"image": name,
		})


# Encode a Batch
@torch.no_grad()
def encode_batch(
	batch: list,
	captions: dict,
	pipe: StableDiffusion3Pipeline,
	vae: AutoencoderKL,
	pool: ThreadPoolExecutor,
	saver: ThreadPoolExecutor,
	text_dir: str,
	latent_dir: str,
	resolution: int,
	max_sequence_length: int,
	device: torch.device,
	vae_device: torch.device,
) -> Future:
	"""
	Encodes a batch of images and captions, and saves them in the background.

	Args:
		batch (list): (index, image name, JPEG bytes) of each image.
		captions (dict): Image name to its caption.
		pipe (StableDiffusion3Pipeline): SD3 text encoders.
		vae (AutoencoderKL): SD3 VAE.
		pool (ThreadPoolExecutor): Threads that decode the images and run the VAE.
		saver (ThreadPoolExecutor): Threads that save the features.
		text_dir (str): Folder of the text files.
		latent_dir (str): Folder of the latent files.
		resolution (int): Latent resolution.
		max_sequence_length (int): T5 token length.
		device (torch.device): Device of the text encoders.
		vae_device (torch.device): Device of the VAE.

	Returns:
		Future: The save of this batch.
	"""
	# Images and captions
	images = list(pool.map(lambda item: load_image(item[2], resolution), batch))
	texts = [captions[name] for _, name, _ in batch]

	# Latents on the VAE's GPU, 4 images at a time, while the text encoders run
	latents = pool.submit(lambda: np.concatenate([
		encode_latents(images[j:j + 4], vae, vae_device)
		for j in range(0, len(images), 4)
	]))

	# Text embeddings
	prompt_embeds, _, pooled_embeds, _ = pipe.encode_prompt(
		prompt=texts, prompt_2=texts, prompt_3=texts,
		device=device, num_images_per_prompt=1,
		do_classifier_free_guidance=False,
		max_sequence_length=max_sequence_length,
	)
	prompt_embeds = prompt_embeds.cpu().numpy().astype(np.float16)
	pooled_embeds = pooled_embeds.cpu().numpy().astype(np.float16)

	return saver.submit(
		save_batch, batch, texts, prompt_embeds, pooled_embeds, latents.result(),
		text_dir, latent_dir,
	)
