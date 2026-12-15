# Importing Libraries
import torch
from torch.utils.data import Dataset
from torch_fidelity import calculate_metrics


# Converting tensors to uint8 for torch_fidelity
class _TensorDataset(Dataset):
	def __init__(self, tensor):
		self.tensor = (tensor.clamp(0, 1) * 255).to(torch.uint8).cpu()

	def __len__(self):
		return self.tensor.shape[0]

	def __getitem__(self, idx):
		return self.tensor[idx]


# Class to compute Inception Score and micro-FID
class InceptionMetrics:
	def __init__(self, device):
		self.cuda = device.type == "cuda"

	@torch.no_grad()
	def compute(self, real_images, fake_images):
		"""
		Compute micro-FID and IS.

		Args:
			real_images: (N, 3, H, W) in [0, 1]
			fake_images: (N, 3, H, W) in [0, 1]
		Returns:
			dict with 'micro_fid' and 'inception_score'
		"""
		metrics = calculate_metrics(
			input1=_TensorDataset(fake_images),
			input2=_TensorDataset(real_images),
			isc=True,
			fid=True,
			cuda=self.cuda,
			batch_size=64,
			verbose=False,
		)

		return {
			"micro_fid": metrics["frechet_inception_distance"],
			"inception_score": metrics["inception_score_mean"],
		}
