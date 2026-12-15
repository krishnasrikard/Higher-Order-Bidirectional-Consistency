"""
Turns the Recap-DataComp-1B shards from download_recap_datacomp.py into the latents and
text features used in training.

It writes, under <output_dir>/train/:
- text/<i>.npy holds the recaption and its SD3 text embeddings.
- 512x512/<i>.npy holds the VAE latent.
- empty_context.npz at the top level holds the embedding of the empty prompt.
"""
# Importing Libraries
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

import torch
from diffusers import AutoencoderKL, StableDiffusion3Pipeline

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))
warnings.filterwarnings("ignore")
import tarfile
from tqdm import tqdm
from queue import Queue
from threading import Thread
from concurrent.futures import ThreadPoolExecutor
from utils.data.sd3_features import encode_batch


# Read the Tars
def read_tars(tar_paths: list, queue: Queue) -> None:
	"""
	Reads the tars one after another and queues every image, in stored order.

	Args:
		tar_paths (list): Paths of the tars, in order.
		queue (Queue): Gets (image key, JPEG bytes), and None after the last tar.
	"""
	try:
		for tar_path in tar_paths:
			with tarfile.open(tar_path, mode="r|") as archive:
				for member in archive:
					# The caption next to each image is read from the index instead
					if member.name.endswith(".jpg"):
						data = archive.extractfile(member).read()
						queue.put((member.name[:-4], data))
	finally:
		queue.put(None)


# Main function
def main(
	dataset_dir: str,
	output_dir: str,
	sd3_model: str,
	caption_column: str,
	num_images: int,
	resolution: int,
	max_sequence_length: int,
	batch_size: int,
	seed: int,
	device: str,
	vae_device: str,
) -> None:
	"""
	Encodes the first num_images downloaded images, in the order of the shards.

	Args:
		dataset_dir (str): Folder of the download, with raw/ and index/.
		output_dir (str): Root of the features.
		sd3_model (str): SD3 repository or local path.
		caption_column (str): Index column of the captions.
		num_images (int): Images to encode.
		resolution (int): Latent resolution.
		max_sequence_length (int): T5 token length.
		batch_size (int): Images per encoder call.
		seed (int): Seed of the VAE posterior sample.
		device (str): Device of the text encoders.
		vae_device (str): Device of the VAE.
	"""
	# Basics
	device = torch.device(device)
	vae_device = torch.device(vae_device)

	# The VAE posterior is sampled, so a rerun without seeds gives different latents.
	torch.manual_seed(seed)

	# Output folders
	split_dir = os.path.join(output_dir, "train")
	text_dir = os.path.join(split_dir, "text")
	latent_dir = os.path.join(split_dir, f"{resolution}x{resolution}")
	os.makedirs(text_dir, exist_ok=True)
	os.makedirs(latent_dir, exist_ok=True)

	# The index of each shard lists its images in stored order
	index_dir = os.path.join(dataset_dir, "index")
	shard_names = sorted(os.listdir(index_dir))
	rows = pa.concat_tables([
		pq.read_table(os.path.join(index_dir, name), columns=["key", caption_column])
		for name in shard_names
	])
	keys = rows.column("key").to_pylist()

	# Captions
	captions = {}
	for key, caption in zip(keys, rows.column(caption_column).to_pylist()):
		assert caption.strip(), f"Empty caption in {key}"
		captions[key] = caption.strip()

	# Tars of the shards, in the same order
	tar_paths = [
		os.path.join(dataset_dir, "raw", name.replace(".parquet", ".tar"))
		for name in shard_names
	]

	# Logging
	print ("Number of tars:", len(tar_paths))
	print ("Number of images:", len(keys))

	# Every image is downloaded, every key names one image, and every shard has its tar
	assert len(keys) >= num_images, f"Only {len(keys)} images are downloaded"
	assert len(captions) == len(keys), "Keys are not unique"
	for tar_path in tar_paths:
		assert os.path.exists(tar_path), f"Tar not found: {tar_path}"

	# The tars are read in a background thread
	queue = Queue(maxsize=1024)
	Thread(target=read_tars, args=(tar_paths, queue), daemon=True).start()

	# Load the SD3 VAE
	print ("Loading the SD3 VAE")
	vae = AutoencoderKL.from_pretrained(
		sd3_model, subfolder="vae", torch_dtype=torch.float32
	).to(vae_device)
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

	# Images whose text file is already written are skipped
	done = set(os.listdir(text_dir))
	print ("Images already encoded:", len(done))

	# The first num_images images in shard order, so the set is fixed
	pool = ThreadPoolExecutor(16)
	saver = ThreadPoolExecutor(4)
	saves, batch = [], []
	for index in tqdm(range(num_images), desc="Extracting"):
		# The tars hold the images in index order
		item = queue.get()
		assert item is not None, f"The tars end after {index} images"
		key, data = item
		assert key == keys[index], f"Image {index} is {key}, not {keys[index]}"

		# Images to encode
		if f"{index:07d}.npy" not in done:
			batch.append((index, key, data))

		# Encode once the batch is full, while at most 4 batches wait to be saved
		is_full = len(batch) == batch_size
		is_rest = index == num_images - 1 and len(batch) > 0
		if is_full or is_rest:
			saves.append(encode_batch(
				batch, captions, pipe, vae, pool, saver, text_dir, latent_dir,
				resolution, max_sequence_length, device, vae_device,
			))
			batch = []
			while len(saves) > 4:
				saves.pop(0).result()

	# The last saves
	for save in saves:
		save.result()

	# Logging
	written = len(os.listdir(text_dir))
	assert written == num_images, f"Wrote {written} text files, expected {num_images}"
	print ("Images written:", written)
	print ("Saved to:", split_dir)


# Main Execution
if __name__ == "__main__":
	# Recap-DataComp folder
	recap_dir = "datasets/recap_datacomp_1m"

	# Extract the features
	main(
		dataset_dir=recap_dir,
		output_dir=recap_dir,
		sd3_model="stabilityai/stable-diffusion-3-medium-diffusers",
		caption_column="re_caption",
		num_images=1000000,
		resolution=512,
		max_sequence_length=256,
		batch_size=16,
		seed=0,
		device="cuda:0",
		vae_device="cuda:1",
	)
