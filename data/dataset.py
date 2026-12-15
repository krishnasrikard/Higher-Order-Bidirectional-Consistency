"""
Reference: https://github.com/zhuyu-cs/MeanFlow/
"""
# Importing Libraries
import numpy as np
import PIL
import PIL.Image
from PIL import Image

import torch
import lmdb
from torch.utils.data import Dataset
from datasets import load_from_disk
from torchvision.datasets import ImageFolder
from torchvision import transforms

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))
import pickle
import random
import glob
import json


# Center Crop Function
def center_crop_arr(pil_image: Image.Image, image_size: int = 256) -> Image.Image:
	"""
	Center crop the given PIL image to the specified image size.
	Args:
		pil_image: PIL Image to be cropped
		image_size: Size to crop the image to
	Returns:
		PIL Image cropped to the specified size
	"""
	# While the minimum dimension of the image is greater than or equal to twice the target size, 
	# resize the image by halving its dimensions using box interpolation.
	while min(*pil_image.size) >= 2 * image_size:
		pil_image = pil_image.resize(
			tuple(x // 2 for x in pil_image.size), resample=Image.BOX
		)

	# Resize the image by scaling its smallest dimension to the target size using bicubic interpolation
	scale = image_size / min(*pil_image.size)
	pil_image = pil_image.resize(
		tuple(round(x * scale) for x in pil_image.size), resample=Image.BICUBIC
	)

	# Find and return center crop
	arr = np.array(pil_image)
	crop_y = (arr.shape[0] - image_size) // 2
	crop_x = (arr.shape[1] - image_size) // 2
	return Image.fromarray(arr[crop_y: crop_y + image_size, crop_x: crop_x + image_size])


# Hugging Face Image and Latent Dataset class for training and validation splits
class ImageFolderLatentDataset(Dataset):
	PRECOMPUTED = [
		"sdvae-ft-mse-f8d4",
	]

	def __init__(self, vae_name, data_dir, resolution=256, split="train"):
		# Assertions
		assert vae_name in self.PRECOMPUTED, f"VAE {vae_name} not found in {self.PRECOMPUTED}"

		# Split configuration
		split_str = "val" if split == "val" else ""

		# # Load Image and Latent datasets from ImageFolder and Hugging Face disk
		self.img_dataset = ImageFolder(
			os.path.join(data_dir, "imagenet", split)
		)
		self.latent_dataset = load_from_disk(
			os.path.join(data_dir, f"imagenet-latents-{vae_name}", split_str)
		)

		# Define a transformation to center crop the image to the specified resolution
		self.transform_train = transforms.Lambda(
			lambda img: center_crop_arr(np.array(img.convert("RGB")), resolution)
		)

		# Assertion to ensure both datasets have the same length
		assert len(self.img_dataset) == len(self.latent_dataset), \
			"Image and latent dataset must have the same length"

	def __getitem__(self, idx):
		# Load Image, its latent representation, and label by index
		image, label = self.img_dataset[idx]
		latent = self.latent_dataset[idx]["data"]
		
		# Apply the transformation to the image
		image = self.transform_train(image)
		image = image.transpose(2, 0, 1)
		
		return torch.tensor(latent), torch.from_numpy(image), torch.tensor(label)

	def __len__(self):
		return len(self.img_dataset)



# Load Hugging Face Image Dataset for training and validation splits
class HFImageDataset(Dataset):
	def __init__(self, data_dir, split="train"):
		# Dataset directory and split configuration
		self.data_dir = data_dir
		split_str = "val" if split == "val" else ""
		
		# Load the dataset from the Hugging Face disk
		self.img_dataset = load_from_disk(
			os.path.join(data_dir, f"imagenet-latents-images", split_str)
		)

	def __getitem__(self, idx):
		# Load an image and its label by index
		img_elem = self.img_dataset[idx]
		image, label = img_elem["image"], img_elem["label"]
		
		# Convert the image to a NumPy array, ensure it's in RGB format
		# Transpose it to channel-first format
		image = np.array(image.convert("RGB")).transpose(2, 0, 1)
		
		return torch.from_numpy(image), torch.tensor(label)

	def __len__(self):
		return len(self.img_dataset)



# Hugging Face Image and Latent Dataset class for training and validation splits
class HFImgLatentDataset(Dataset):
	PRECOMPUTED = [
		"sdvae-ft-mse-f8d4",
	]

	def __init__(self, vae_name, data_dir, split="train"):
		# Assertions
		assert vae_name in self.PRECOMPUTED, f"VAE {vae_name} not found in {self.PRECOMPUTED}"

		# Split configuration
		split_str = "val" if split == "val" else ""

		# Load Image and Latent datasets from Hugging Face disk
		self.img_dataset = load_from_disk(
			os.path.join(data_dir, "imagenet-latents-images", split_str)
		)
		self.latent_dataset = load_from_disk(
			os.path.join(data_dir, f"imagenet-latents-{vae_name}", split_str)
		)

		# Assertion to ensure both datasets have the same length
		assert len(self.img_dataset) == len(self.latent_dataset), \
			"Image and latent dataset must have the same length"

	def __getitem__(self, idx):
		# Load Image, its latent representation, and label by index
		img_elem = self.img_dataset[idx]
		image, label = img_elem["image"], img_elem["label"]
		latent = self.latent_dataset[idx]["data"]

		# Convert the image to a NumPy array, ensure it's in RGB format
		# Transpose it to channel-first format
		image = np.array(image.convert("RGB")).transpose(2, 0, 1)
		
		return torch.tensor(latent), torch.from_numpy(image), torch.tensor(label)

	def __len__(self):
		return len(self.img_dataset)



# Hugging Face Dataset class for training and validation splits
class HFLatentDataset(Dataset):
	PRECOMPUTED = [
		"sdvae-ft-mse-f8d4",
	]

	def __init__(self, vae_name, data_dir, split="train"):
		# Assertions
		assert vae_name in self.PRECOMPUTED, f"VAE {vae_name} not found in {self.PRECOMPUTED}"

		# Split configuration
		split_str = "val" if split == "val" else ""

		# Load Image and Latent datasets from Hugging Face disk
		self.img_dataset = load_from_disk(
			os.path.join(data_dir, "imagenet-latents-images", split_str)
		)
		self.latent_dataset = load_from_disk(
			os.path.join(data_dir, f"imagenet-latents-{vae_name}", split_str)
		)

		# Assertion to ensure both datasets have the same length
		assert len(self.img_dataset) == len(self.latent_dataset), \
			"Image and latent dataset must have the same length"

	def __getitem__(self, idx):
		# Load latent representation, and label by index
		latent = self.latent_dataset[idx]["data"]
		label = self.img_dataset[idx]["label"]
		
		return torch.tensor(latent), torch.tensor(label)

	def __len__(self):
		return len(self.latent_dataset)


# Load Data from LMDB file
class LMDBLatentsDataset(torch.utils.data.Dataset):
	def __init__(self, lmdb_path: str, flip_prob: float = 0.5):
		"""
		Read LMDB Latents Dataset.

		Args:
			lmdb_path (str): LMDB dataset path.
			flip_prob (float): flip or upflip.
		"""
		# Self Attributes
		self.lmdb_path = lmdb_path
		self.flip_prob = flip_prob

		# Initialize LMDB environment for each worker
		# Will be lazy initialized (one per worker)
		self.env = None 
		
		# Read length using a temporary connection (closed immediately)
		tmp_env = lmdb.open(
			self.lmdb_path,
			readonly=True,
			lock=False,
			readahead=False,
			meminit=False
		)
		
		# Read number of samples
		with tmp_env.begin() as txn:
			self.length = int(txn.get('num_samples'.encode()).decode())
		tmp_env.close()
	
	def _init_env(self):
		"""
		Lazily initialize LMDB environment.
		This is called once per worder.
		"""
		if self.env is None:
			self.env = lmdb.open(
				self.lmdb_path,
				readonly=True,
				lock=False,
				readahead=False,
				meminit=False
			)
	
	def __len__(self):
		return self.length
	
	def __getitem__(self, index):
		"""
		Get item from dataset.

		Args:
			index (int): index of the item

		Returns:
			torch.Tensor: moments
			int: label
		"""
		# Ensure env is initialized in this worker
		self._init_env()

		# Read data from LMDB
		with self.env.begin() as txn:
			# Get data for the given index
			data = txn.get(f'{index}'.encode())	
			
			# Raise error if data is not found
			if data is None:
				raise IndexError(f'Index {index} is out of bounds')
			
			# Load data
			data = pickle.loads(data)
			moments = data['moments']
			moments_flip = data['moments_flip']
			label = data['label']
			
			# Randomly choose moments (original or flipped)
			use_flip = torch.rand(1).item() < self.flip_prob
			
			# Select moments based on flip choice
			moments_to_use = moments_flip if use_flip else moments
			
			# Convert to tensor
			moments_tensor = torch.from_numpy(moments_to_use).float()
			
			return moments_tensor, label
	
	def __del__(self):
		"""Clean up resources when the dataset is garbage collected."""
		if hasattr(self, 'env') and self.env is not None:
			try:
				self.env.close()
			except Exception as e:
				print(f"Error closing LMDB environment: {e}")


# SD3 latents and text embeddings for MeanFlow-family fine-tuning
class SD3FeatureDataset(Dataset):
	def __init__(
		self, 
		data_dir: str, 
		resolution: int = 512,
		split: str="train", 
		ret_caption: bool = False, 
		use_cfg: bool = False, 
		p_uncond: float = 0.0,
		max_images: int = None,
	):
		"""
		SD3 latents with the joint and pooled text embeddings, as utils/data writes them.

		- Each record is one image, not one editing triplet.
		- The extraction script writes the source and the target of every triplet as
		  separate records.
		- The BiFM objective trains on single images. The edit pairing is only used at
		  inference by Algorithm 1.
		- Latents live in <split>/<r>x<r> and the text lives in <split>/text. Record i
		  names the same image in both, so every resolution shares one text copy.

		Args:
			data_dir (str): Root of the extracted SD3 features.
			resolution (int): Which latent folder to read, as in 512 or 1024.
			split (str): "train" or "dev".
			ret_caption (bool): Also return the caption string.
			use_cfg (bool): Replace the context with the null context with probability p_uncond.
			p_uncond (float): Probability of the null context when use_cfg is set. The
				BiFM paper fine-tunes without guidance, so this defaults to zero.
			max_images (int): Train on a random subset of this many records.
		"""
		# Split configuration and options
		split_str = "dev" if split == "dev" else "train"
		self.ret_caption = ret_caption
		self.use_cfg = use_cfg
		self.p_uncond = p_uncond

		# Gather the per-image latents, and the text that goes with them
		latent_dir = os.path.join(data_dir, split_str, f"{resolution}x{resolution}")
		self.text_dir = os.path.join(data_dir, split_str, "text")
		self.files = sorted(glob.glob(os.path.join(latent_dir, "*.npy")))
		assert len(self.files) > 0, f"No latents found in {latent_dir}"
		assert os.path.isdir(self.text_dir), f"No text folder at {self.text_dir}"

		# Take a subset.
		if max_images is not None and max_images < len(self.files):
			self.files = self.files[:max_images]

		# Null context (SD3 embedding of the empty string) for classifier-free guidance
		empty = np.load(os.path.join(data_dir, "empty_context.npz"))
		self.empty_encoder_hidden_states = empty["encoder_hidden_states"]
		self.empty_pooled_projections = empty["pooled_projections"]

	def __getitem__(self, idx):
		# Latent and text features
		latent = np.load(self.files[idx]).astype(np.float32)
		text = np.load(
			os.path.join(self.text_dir, os.path.basename(self.files[idx])),
			allow_pickle=True
		).item()
		encoder_hidden_states = text["encoder_hidden_states"]
		pooled_projections = text["pooled_projections"]

		# Data-level classifier-free guidance
		if self.use_cfg and random.random() < self.p_uncond:
			encoder_hidden_states = self.empty_encoder_hidden_states
			pooled_projections = self.empty_pooled_projections

		encoder_hidden_states = encoder_hidden_states.astype(np.float32)
		pooled_projections = pooled_projections.astype(np.float32)

		if self.ret_caption:
			return (
				torch.from_numpy(latent),
				torch.from_numpy(encoder_hidden_states),
				torch.from_numpy(pooled_projections),
				text["caption"],
			)

		return (
			torch.from_numpy(latent),
			torch.from_numpy(encoder_hidden_states),
			torch.from_numpy(pooled_projections),
		)

	def __len__(self):
		return len(self.files)
