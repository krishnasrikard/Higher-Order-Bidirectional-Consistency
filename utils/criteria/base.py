# Importing Libraries
import torch
import numpy as np

# Base class for MeanFlow loss
class BaseSILoss(torch.nn.Module):
	def __init__(
		self,
		path_type: str = "linear",
		weighting: str = "uniform",
		time_sampler: str = "logit_normal", 
		time_mu: float = -2.0,
		time_sigma: float = 2.0, 
		time_mu_r: float = None,
		time_sigma_r: float = None,
		time_shift: float = 1.0,
		ratio_r_not_equal_t: float = 0.25,
		adaptive_p: float = 1.0,
	):
		"""
		Base class for MeanFlow Loss.
		
		Args:
			path_type (str): Interpolation path type, "linear" or "cosine"
			weighting (str): Loss weighting strategy, "uniform" or "adaptive"
			time_sampler (str): Time sampling strategy, "uniform" or "logit_normal"
			time_mu (float): Mean for logit_normal time sampling
			time_sigma (float): Std for logit_normal time sampling
			time_mu_r (float): Mean of the r distribution, used by "logit_normal_t_and_r". Falls back to time_mu
			time_sigma_r (float): Std of the r distribution, used by "logit_normal_t_and_r". Falls back to time_sigma
			time_shift (float): SD3's timestep shift s, applied to every drawn time as
				s * t / (1 + (s - 1) * t). One leaves the times unchanged.
			ratio_r_not_equal_t (float): Ratio of samples where r≠t (e.g., 0.75 means 75% of samples have r≠t)
			adaptive_p (float): Power parameter for adaptive weighting (higher means more focus on hard samples)
		"""
		super().__init__()

		# Self Attributes
		self.path_type = path_type
		self.weighting = weighting
		
		# Time Sampling Config
		self.time_sampler = time_sampler
		self.time_mu = time_mu
		self.time_sigma = time_sigma
		self.time_mu_r = time_mu if time_mu_r is None else time_mu_r
		self.time_sigma_r = time_sigma if time_sigma_r is None else time_sigma_r
		self.time_shift = float(time_shift)
		self.ratio_r_not_equal_t = ratio_r_not_equal_t
		
		# Adaptive weight config
		self.adaptive_p = adaptive_p

		# Label dropout config for unconditional training
		self.label_dropout_prob = None

	def interpolant(self, t: torch.Tensor):
		"""
		Define interpolation function.

		Args:
			t (torch.Tensor): Time steps.
		Returns:
			alpha_t (torch.Tensor): Interpolation coefficient for the image
			sigma_t (torch.Tensor): Interpolation coefficient for the noise
			d_alpha_t (torch.Tensor): Derivative of alpha_t with respect to t
			d_sigma_t (torch.Tensor): Derivative of sigma_t with respect to t
		"""
		if self.path_type == "linear":
			alpha_t = 1 - t
			sigma_t = t
			d_alpha_t = -1
			d_sigma_t =  1
		elif self.path_type == "cosine":
			alpha_t = torch.cos(t * np.pi / 2)
			sigma_t = torch.sin(t * np.pi / 2)
			d_alpha_t = -np.pi / 2 * torch.sin(t * np.pi / 2)
			d_sigma_t =  np.pi / 2 * torch.cos(t * np.pi / 2)
		else:
			raise NotImplementedError()

		return alpha_t, sigma_t, d_alpha_t, d_sigma_t
	
	def sample_time_steps(self, batch_size: int, device: torch.device):
		"""
		Sample time steps (r, t) according to the configured sampler.

		Args:
			batch_size (int): Number of samples in the batch
			device (torch.device): Device to place the sampled time steps
		Returns:
			r (torch.Tensor): Sampled time steps r
			t (torch.Tensor): Sampled time steps t
		"""
		# Step-0: The v1 sampler from py-meanflow, which its paper does not use. Both
		# variants draw t and r independently. v0 orders the pair first and then forces
		# r=t, so those samples carry the larger of the two draws. v1 forces r=t first and
		# clamps last, so t keeps its own marginal, and r gets its own distribution.
		if self.time_sampler == "logit_normal_t_and_r":
			t = torch.sigmoid(
				torch.randn(batch_size, device=device) * self.time_sigma + self.time_mu
			)
			r = torch.sigmoid(
				torch.randn(batch_size, device=device) * self.time_sigma_r + self.time_mu_r
			)

			# SD3's timestep shift on both draws, as in Step-1a below
			shift = self.time_shift
			t = shift * t / (1 + (shift - 1) * t)
			r = shift * r / (1 + (shift - 1) * r)

			# Control the proportion of r=t samples, before any ordering
			fraction_equal = 1.0 - self.ratio_r_not_equal_t
			equal_mask = torch.rand(batch_size, device=device) < fraction_equal
			r = torch.where(equal_mask, t, r)

			# Ensure r never sits above t
			r = torch.minimum(t, r)
			return r.contiguous(), t.contiguous()

		# Step-1: Sample two time points
		if self.time_sampler == "uniform":
			time_samples = torch.rand(batch_size, 2, device=device)
		elif self.time_sampler == "logit_normal":
			normal_samples = torch.randn(batch_size, 2, device=device)
			normal_samples = normal_samples * self.time_sigma + self.time_mu
			time_samples = torch.sigmoid(normal_samples)
		else:
			raise ValueError(f"Unknown time sampler: {self.time_sampler}")

		# Step-1a: SD3's timestep shift, which moves the draws towards noise. It keeps
		# their order, and a shift of one returns them unchanged bit for bit.
		shift = self.time_shift
		time_samples = shift * time_samples / (1 + (shift - 1) * time_samples)

		# Step-1b: When every sample has r=t the ordering of the pair is meaningless, so
		# take a single raw draw instead of the larger of the two. Sorting and keeping the
		# maximum would push t to Beta(2,1) (density 2t, mean 2/3) rather than the intended
		# marginal, which matters for the plain flow-matching reduction where t must follow
		# the sampler's own distribution. Guarded on the ratio so any config with r≠t
		# samples keeps the original sorted behaviour exactly.
		if self.ratio_r_not_equal_t == 0.0:
			t = time_samples[:, 0].contiguous()
			return t.clone(), t

		# Step-2: Ensure t > r by sorting
		# The columns are strided views. torch.func.jvp needs a dual tensor whose
		# tangent layout matches its primal, so they are materialised here.
		sorted_samples, _ = torch.sort(time_samples, dim=1)
		r = sorted_samples[:, 0].contiguous()
		t = sorted_samples[:, 1].contiguous()
		
		# Step-3: Control the proportion of r=t samples (e.g., 0.75 means 75% of samples have r!=t)
		fraction_equal = 1.0 - self.ratio_r_not_equal_t
		
		# Create a mask for samples where r should equal t
		equal_mask = torch.rand(batch_size, device=device) < fraction_equal
		
		# Apply the mask: where equal_mask is True, set r=t (replace)
		r = torch.where(equal_mask, t, r)
		
		return r, t

	def precomputation(
		self,
		model: torch.nn.Module,
		images: torch.Tensor,
		model_kwargs: dict = None,
	):
		"""
		Compute MeanFlow loss.
		Args:
			model (torch.nn.Module): The velocity model to be trained
			images (torch.Tensor): Batch of input images
			model_kwargs (dict, optional): Additional keyword arguments for the model (e.g., labels)
		Returns:
			loss (torch.Tensor): Per-sample loss values
			metrics (dict): Dictionary of detached metrics for logging
		"""
		# Handle model_kwargs safely
		if model_kwargs is None:
			model_kwargs = {}
		else:
			model_kwargs = model_kwargs.copy()

		# Get batch size and device
		batch_size = images.shape[0]
		device = images.device

		# Initialize unconditional mask for samples that will be treated as unconditional during training (used for CFG)
		unconditional_mask = torch.zeros(batch_size, dtype=torch.bool, device=device)
		if model_kwargs.get('y') is not None and self.label_dropout_prob > 0:
			# Get a copy of the labels and apply dropout to create unconditional samples
			y = model_kwargs['y'].clone()
			batch_size = y.shape[0]
			unwrapped_model = getattr(model, "module", model)
			num_classes = unwrapped_model.num_classes

			# Create a dropout mask to determine which samples will have their labels dropped (set to num_classes for unconditional)
			dropout_mask = torch.rand(batch_size, device=y.device) < self.label_dropout_prob
			y[dropout_mask] = num_classes
			model_kwargs['y'] = y

			# Used for unconditional velocity computation
			unconditional_mask = dropout_mask

		# Sample time steps
		r, t = self.sample_time_steps(batch_size, device)
		t_ = t.view(-1, 1, 1, 1)
		r_ = r.view(-1, 1, 1, 1)
		time_diff = t_ - r_

		# Generate Noise
		noises = torch.randn_like(images)

		# Returning updated model_kwargs with potentially modified labels, sampled time steps, time differences, unconditional mask, and generated noises
		return model_kwargs, r, t, t_, r_, time_diff, unconditional_mask, noises
