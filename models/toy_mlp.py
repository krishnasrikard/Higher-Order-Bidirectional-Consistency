"""
The 2D MLP of facebookresearch/flow_matching, examples/2d_flow_matching.ipynb (CC BY-NC 4.0),
with the MeanFlow interval h as a second time input, and an optional class label.
"""
# Importing Libraries
import torch
import torch.nn as nn


# Activation class
class Swish(nn.Module):
	def __init__(self):
		super().__init__()

	def forward(self, x: torch.Tensor) -> torch.Tensor:
		return torch.sigmoid(x) * x


# Model class
class MLP(nn.Module):
	def __init__(
		self,
		input_dim: int = 2,
		time_dim: int = 2,
		hidden_dim: int = 128,
		num_classes: int = 0,
		class_dim: int = 16,
	):
		"""
		Predicts an average velocity from the point and the raw values of t and h. With
		num_classes at 0 it is unconditional and identical to the flow_matching MLP.

		Args:
			input_dim (int): Dimension of the data.
			time_dim (int): Number of time inputs, t and h.
			hidden_dim (int): Width of every hidden layer.
			num_classes (int): Number of classes, 0 for unconditional.
			class_dim (int): Width of the class embedding.
		"""
		super().__init__()

		# Self.Variables
		self.input_dim = input_dim
		self.time_dim = time_dim
		self.hidden_dim = hidden_dim

		# The losses read num_classes, and use num_classes as the label of a dropped class
		self.num_classes = num_classes

		# Class embedding, with one extra row for the dropped class
		label_dim = 0
		if num_classes > 0:
			self.label_embedding = nn.Embedding(num_classes + 1, class_dim)
			label_dim = class_dim

		self.main = nn.Sequential(
			nn.Linear(input_dim + time_dim + label_dim, hidden_dim),
			Swish(),
			nn.Linear(hidden_dim, hidden_dim),
			Swish(),
			nn.Linear(hidden_dim, hidden_dim),
			Swish(),
			nn.Linear(hidden_dim, hidden_dim),
			Swish(),
			nn.Linear(hidden_dim, input_dim),
		)

	def forward(
		self,
		x: torch.Tensor,
		t: torch.Tensor,
		h: torch.Tensor = None,
		y: torch.Tensor = None,
		**kwargs,
	) -> torch.Tensor:
		"""
		Args:
			x (torch.Tensor): Points of shape (B, 2, 1, 1).
			t (torch.Tensor): Current time of shape (B,).
			h (torch.Tensor): Signed interval t - r of shape (B,). Defaults to zeros.
			y (torch.Tensor): Class labels of shape (B,), required when num_classes > 0.
			**kwargs: Ignored, so the losses' model_kwargs are tolerated.

		Returns:
			torch.Tensor: Velocity of shape (B, 2, 1, 1).
		"""
		sz = x.size()
		x = x.reshape(-1, self.input_dim)
		if h is None:
			h = torch.zeros_like(t)

		t = t.reshape(-1, 1).float()
		h = h.reshape(-1, 1).float()

		t = t.reshape(-1, 1).expand(x.shape[0], 1)
		h = h.reshape(-1, 1).expand(x.shape[0], 1)
		inputs = [x, t, h]

		# Class embedding, for a conditional model
		if self.num_classes > 0:
			assert y is not None, "A conditional MLP needs class labels y"
			inputs.append(self.label_embedding(y))

		output = self.main(torch.cat(inputs, dim=1))

		return output.reshape(*sz)


# Main Execution
if __name__ == "__main__":
	F = MLP()
	x = torch.randn(5, 2, 1, 1)
	t = torch.rand(5)
	print ("Output shape:", F(x, t, h=-t).shape)
	print ("Parameters: {:,}".format(sum(p.numel() for p in F.parameters())))
