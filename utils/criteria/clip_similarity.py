"""
Reference: https://github.com/openai/CLIP/ (used for text-to-image CLIP-score evaluation)
"""
# Importing Libraries
import numpy as np

import torch
import torch.nn as nn
import torch.nn.functional as F

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
import clip

class ClipSimilarity(nn.Module):
	def __init__(self, clip_model: str = "ViT-L/14", device: torch.device = "cuda") -> None:
		"""
		Initialize the CLIP similarity scorer.

		Args:
			clip_model (str): CLIP backbone name (e.g. "ViT-L/14"). Defaults to "ViT-L/14".
			device (torch.device): Device to load the CLIP model on.
		"""
		super().__init__()

		# Load CLIP
		self.device = device
		self.model, _ = clip.load(clip_model, device=device)
		self.model.eval()
		for p in self.model.parameters():
			p.requires_grad_(False)

		# CLIP input resolution (e.g. 224 for ViT-L/14)
		self.input_resolution = self.model.visual.input_resolution

		# CLIP Image Normalization Constants
		self.register_buffer(
			"image_mean",
			torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
		)
		self.register_buffer(
			"image_std",
			torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
		)

		# Move to device and set dtype to match the CLIP model (e.g. fp16 on CUDA)
		self.to(device)
		self.model_dtype = next(self.model.parameters()).dtype

	def preprocess_images(self, images: torch.Tensor) -> torch.Tensor:
		"""
		Resize images to the CLIP input resolution and normalise them with the CLIP
		mean/std. Assumes input images are in the [0, 1] range.

		Args:
			images (torch.Tensor): Images of shape (B, 3, H, W) in the [0, 1] range.

		Returns:
			torch.Tensor: Preprocessed images of shape (B, 3, res, res).
		"""
		images = images.to(self.device)
		images = F.interpolate(
			images,
			size=(self.input_resolution, self.input_resolution),
			mode="bicubic",
			align_corners=False,
		)
		images = images.clamp(0.0, 1.0)
		images = (images - self.image_mean) / self.image_std
		return images

	@torch.no_grad()
	def forward(self, images: torch.Tensor, texts: list) -> torch.Tensor:
		"""
		Compute the per-sample CLIP-score between images and their target captions.

		Args:
			images (torch.Tensor): Generated images of shape (B, 3, H, W) in [0, 1].
			texts (list): List of B caption strings (one per image).

		Returns:
			torch.Tensor: Per-sample cosine similarity of shape (B,) on `self.device`.
		"""
		# Assertions
		assert images.shape[0] == len(texts), \
			f"Batch mismatch: {images.shape[0]} images vs {len(texts)} texts."

		# Encode images
		image_input = self.preprocess_images(images).to(self.model_dtype)
		image_features = self.model.encode_image(image_input)
		image_features = F.normalize(image_features.float(), dim=-1)

		# Encode texts
		text_tokens = clip.tokenize(texts, truncate=True).to(self.device)
		text_features = self.model.encode_text(text_tokens)
		text_features = F.normalize(text_features.float(), dim=-1)

		# Per-sample cosine similarity
		similarity = (image_features * text_features).sum(dim=-1)
		return similarity
