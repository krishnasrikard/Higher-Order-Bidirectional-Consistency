"""
Stands in for torchmetrics' CLIPScore where PnPInversion's MetricsCalculator calls it.

torchmetrics 1.9 expects a tensor from get_image_features, but transformers 5 returns
an output object, so its CLIPScore fails on the first call. Images go through the PIL
image processor, as in transformers 4.30, because the torchvision processor that
transformers 5 uses by default gives slightly different pixels.

Reference: https://github.com/Lightning-AI/torchmetrics, clip_score.py
"""
# Importing Libraries
import torch
import torch.nn as nn
from transformers import CLIPModel, CLIPProcessor
from transformers.models.clip.image_processing_pil_clip import CLIPImageProcessorPil


# CLIP score of one image and one prompt
class CLIPScore(nn.Module):
	def __init__(self, model_name_or_path: str = "openai/clip-vit-large-patch14"):
		"""
		Loads CLIP in float32 with the PIL image processor.

		Args:
			model_name_or_path (str): Hugging Face name or path of the CLIP model.
		"""
		super().__init__()

		# CLIP and its processor
		self.model = CLIPModel.from_pretrained(model_name_or_path, dtype=torch.float32)
		self.model.eval()
		self.processor = CLIPProcessor.from_pretrained(model_name_or_path)
		self.processor.image_processor = CLIPImageProcessorPil.from_pretrained(
			model_name_or_path
		)
		self.max_positions = self.model.config.text_config.max_position_embeddings

	def forward(self, images: torch.Tensor, text: str) -> torch.Tensor:
		"""
		Scores the image against the prompt as 100 times their cosine similarity,
		clamped at zero, as torchmetrics does.

		Args:
			images (torch.Tensor): One uint8 image of shape (3, H, W).
			text (str): The prompt.

		Returns:
			torch.Tensor: The CLIP score.
		"""
		# Assertions
		assert images.ndim == 3 and isinstance(text, str), \
			"Expected one image of shape (3, H, W) and one prompt"
		device = next(self.model.parameters()).device

		# Image features
		pixel_values = self.processor(
			images=[images.cpu()], return_tensors="pt", padding=True
		)["pixel_values"]
		image_features = self.model.get_image_features(
			pixel_values.to(device)
		).pooler_output

		# Text features, cut to CLIP's position limit as torchmetrics does
		tokens = self.processor(text=[text], return_tensors="pt", padding=True)
		input_ids = tokens["input_ids"][:, :self.max_positions]
		attention_mask = tokens["attention_mask"][:, :self.max_positions]
		text_features = self.model.get_text_features(
			input_ids=input_ids.to(device), attention_mask=attention_mask.to(device)
		).pooler_output

		# Cosine similarity times 100, clamped at zero
		image_features = image_features / image_features.norm(dim=-1, keepdim=True)
		text_features = text_features / text_features.norm(dim=-1, keepdim=True)
		score = 100 * (image_features * text_features).sum(axis=-1)

		return torch.clamp(score, min=0).sum()


# Main Execution
if __name__ == "__main__":
	# Score a random image against a prompt
	scorer = CLIPScore()
	image = torch.randint(0, 256, (3, 512, 512), dtype=torch.uint8)
	print ("CLIP score:", scorer(image, "A cat resting on an open laptop.").item())
