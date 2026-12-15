# Importing Libraries
import numpy as np

import torch


# Number of classes of each 2D target, for class-conditional runs. The spiral has none.
num_classes_2d = {"two_moons": 2}


# Sample a 2D Target
def sample_2d(
	name: str,
	batch_size: int,
	generator: torch.Generator,
	device: torch.device,
) -> tuple:
	"""
	Samples one batch of a 2D target, shaped (B, 2, 1, 1) so the image losses run unchanged.
	Each point of the two moons gets the moon it came from as its class label. The spiral
	has no classes and returns None.

	Args:
		name (str): "two_moons" or "spiral".
		batch_size (int): Number of points.
		generator (torch.Generator): Source of randomness, on the CPU.
		device (torch.device): Device for the batch.

	Returns:
		tuple: Points of shape (B, 2, 1, 1), and labels of shape (B,) or None.
	"""
	if name == "two_moons":
		# Two interleaved half circles, emitted top moon first
		half = batch_size // 2
		angle_top = torch.rand(half, generator=generator) * np.pi
		angle_bottom = torch.rand(batch_size - half, generator=generator) * np.pi
		top = torch.stack([torch.cos(angle_top), torch.sin(angle_top)], dim=1)
		bottom = torch.stack([1.0 - torch.cos(angle_bottom), 0.5 - torch.sin(angle_bottom)], dim=1)
		points = torch.cat([top, bottom], dim=0) * 3.0 - torch.tensor([1.5, 0.75])
		points = points + torch.randn(batch_size, 2, generator=generator) * 0.15
		labels = torch.cat([torch.zeros(half), torch.ones(batch_size - half)]).long()

	elif name == "spiral":
		# Archimedean spiral
		theta = torch.sqrt(torch.rand(batch_size, generator=generator)) * 3.0 * np.pi
		radius = theta * 0.45
		points = torch.stack([radius * torch.cos(theta), radius * torch.sin(theta)], dim=1)
		points = points + torch.randn(batch_size, 2, generator=generator) * 0.1
		labels = None

	else:
		assert False, f"Unknown 2D target {name!r}"

	if labels is not None:
		labels = labels.to(device)

	return points.reshape(batch_size, 2, 1, 1).to(device), labels


# Main Execution
if __name__ == "__main__":
	generator = torch.Generator().manual_seed(0)
	for name in ["two_moons", "spiral"]:
		points, labels = sample_2d(name, 4096, generator, torch.device("cpu"))
		points = points.reshape(-1, 2)
		print(f"{name:<16s} mean {points.mean(0).tolist()}  std {points.std(0).tolist()}")
