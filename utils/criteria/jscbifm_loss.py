# Importing Libraries
import torch

from .base import BaseSILoss
from .mf_loss import MeanFlow_Loss


# Joint-Self-Consistent BiFM Loss
class JSCBiFM_Loss(BaseSILoss):
	def __init__(
		self,
		path_type: str = "linear",
		weighting: str = "uniform",
		time_sampler: str = "logit_normal",
		time_mu: float = -0.4,
		time_sigma: float = 1.0,
		time_mu_r: float = None,
		time_sigma_r: float = None,
		ratio_r_not_equal_t: float = 0.75,
		adaptive_p: float = 1.0,
		label_dropout_prob: float = 0.1,
		w_scbifm_term: float = 1.0,
		w_hoscbifm_term: float = 1.0,
		jscbifm_norm_p: float = 1.0,
		jscbifm_norm_eps: float = 0.01,
		jscbifm_warmup_steps: int = 10000,
		hoscbifm_warmup_steps: int = None,
		cfg_omega: float = 1.0,
		cfg_kappa: float = 0.0,
		cfg_min_t: float = 0.0,
		cfg_max_t: float = 0.8,
		loss_reduction: str = "sum",
	):
		"""
		Compute Joint-Self-Consistent BiFM loss function.

		Args:
			path_type (str): Interpolation path type, "linear" or "cosine"
			weighting (str): Loss weighting strategy, "uniform" or "adaptive"
			time_sampler (str): Time sampling strategy, "uniform" or "logit_normal"
			time_mu (float): Mean for logit_normal time sampling
			time_sigma (float): Std for logit_normal time sampling
			time_mu_r (float): Mean of the r distribution, used by "logit_normal_t_and_r". Falls back to time_mu
			time_sigma_r (float): Std of the r distribution, used by "logit_normal_t_and_r". Falls back to time_sigma
			ratio_r_not_equal_t (float): Ratio of samples where r≠t
			adaptive_p (float): Power parameter for adaptive weighting
			label_dropout_prob (float): Probability of dropping out labels
			w_scbifm_term (float): Weight for the Self-Consistent BiFM loss
			w_hoscbifm_term (float): Weight for the HighOrder-Self-Consistent BiFM loss
			jscbifm_norm_p (float): Robust Lp norm exponent
			jscbifm_norm_eps (float): Epsilon for numerical stability
			jscbifm_warmup_steps (int): Number of consistency-loss warmup steps
			hoscbifm_warmup_steps (int): Warmup steps of the HO term alone. None uses jscbifm_warmup_steps
			cfg_omega (float): Omega parameter for CFG velocity mixing
			cfg_kappa (float): Kappa parameter for CFG velocity mixing
			cfg_min_t (float): Minimum time for CFG to be applied
			cfg_max_t (float): Maximum time for CFG to be applied
			loss_reduction (str): Reduction used by the MeanFlow sub-loss
		"""
		super().__init__(
			path_type=path_type,
			weighting=weighting,
			time_sampler=time_sampler,
			time_mu=time_mu,
			time_sigma=time_sigma,
			time_mu_r=time_mu_r,
			time_sigma_r=time_sigma_r,
			ratio_r_not_equal_t=ratio_r_not_equal_t,
			adaptive_p=adaptive_p,
		)

		# Label dropout config for unconditional training
		self.label_dropout_prob = label_dropout_prob

		# Joint-Self-Consistent BiFM consistency loss config
		self.w_scbifm_term = float(w_scbifm_term)
		self.w_hoscbifm_term = float(w_hoscbifm_term)
		self.jscbifm_norm_p = float(jscbifm_norm_p)
		self.jscbifm_norm_eps = float(jscbifm_norm_eps)
		self.jscbifm_warmup_steps = int(jscbifm_warmup_steps)
		self.hoscbifm_warmup_steps = self.jscbifm_warmup_steps if hoscbifm_warmup_steps is None else int(hoscbifm_warmup_steps)

		# CFG config
		self.cfg_omega = cfg_omega
		self.cfg_kappa = cfg_kappa
		self.cfg_min_t = cfg_min_t
		self.cfg_max_t = cfg_max_t

		# Initialize MeanFlow Loss
		self.meanflow_loss_fn = MeanFlow_Loss(
			path_type=path_type,
			weighting=weighting,
			time_sampler=time_sampler,
			time_mu=time_mu,
			time_sigma=time_sigma,
			time_mu_r=time_mu_r,
			time_sigma_r=time_sigma_r,
			ratio_r_not_equal_t=ratio_r_not_equal_t,
			adaptive_p=adaptive_p,
			label_dropout_prob=label_dropout_prob,
			cfg_omega=cfg_omega,
			cfg_kappa=cfg_kappa,
			cfg_min_t=cfg_min_t,
			cfg_max_t=cfg_max_t,
			loss_reduction=loss_reduction,
		)

	def _robust_norm(self, error: torch.Tensor) -> torch.Tensor:
		"""
		Robust Lp norm applied element-wise: mean (e_i^2 + eps)^(p/2) per sample.

		Args:
			error (torch.Tensor): Element-wise error tensor (B, C, H, W)

		Returns:
			torch.Tensor: Per-sample loss (B,)
		"""
		flattened_error = error.reshape(error.shape[0], -1)
		if self.jscbifm_norm_p == 0.0:
			final_error = torch.mean(flattened_error ** 2, dim=-1)
		else:
			final_error = torch.mean(
				(flattened_error ** 2 + self.jscbifm_norm_eps) ** (
					self.jscbifm_norm_p / 2.0
				),
				dim=-1,
			)

		return final_error

	def _warmup_factor(self, step, warmup_steps=None):
		"""
		Compute warmup factor for the Joint-Self-Consistent BiFM consistency losses.
		Ramps linearly from 0 to 1 over warmup_steps, by default self.jscbifm_warmup_steps.
		A tensor step stays a tensor.
		torch.compile guards on a Python int or float by value, which rebuilds the graph on every step.

		Args:
			step (int or torch.Tensor): Current training step
			warmup_steps (int, optional): Warmup length. None uses self.jscbifm_warmup_steps
		Returns:
			float or torch.Tensor: Warmup factor in [0, 1]
		"""
		if warmup_steps is None:
			warmup_steps = self.jscbifm_warmup_steps
		if warmup_steps <= 0:
			return 1.0
		if torch.is_tensor(step):
			return torch.clamp(step / warmup_steps, max=1.0)

		return min(step / warmup_steps, 1.0)

	def jscbifm_loss(
		self,

		# Original inputs
		model: torch.nn.Module,
		images: torch.Tensor,
		model_kwargs: dict,
		global_step: int,

		# Precomputed values
		r: torch.Tensor, t: torch.Tensor,
		t_: torch.Tensor, r_: torch.Tensor, time_diff: torch.Tensor,
		unconditional_mask: torch.Tensor, noises: torch.Tensor,

		# Miscellaneous
		velocity_data: dict = None,
	) -> tuple:
		"""
		Compute Joint-Self-Consistent BiFM consistency losses.

		Args:
			model (torch.nn.Module): MeanFlow model with model(x, t, h, **kwargs)
			images (torch.Tensor): Batch of input images (x_0)
			model_kwargs (dict): Additional keyword arguments for the model
			global_step (int): Current training step for warmup schedule
			r (torch.Tensor): Start time steps (B,)
			t (torch.Tensor): End time steps (B,)
			t_ (torch.Tensor): End time steps reshaped (B, 1, 1, 1)
			r_ (torch.Tensor): Start time steps reshaped (B, 1, 1, 1)
			time_diff (torch.Tensor): t_ - r_ (B, 1, 1, 1)
			unconditional_mask (torch.Tensor): Unconditional sample mask (B,)
			noises (torch.Tensor): Noise used by the MeanFlow loss
			velocity_data (dict): Cached forward average velocity

		Returns:
			tuple: SCBiFM loss, HighOrder-SCBiFM loss, and logging metrics
		"""
		# Basics
		batch_size = images.shape[0]
		device = images.device

		# Identify off-diagonal samples (r != t). Diagonal samples carry no
		# bidirectional signal and are zeroed out below via torch.where.
		off_diag_mask = (t != r)

		# Early exit if no off-diagonal samples
		# NOTE: Do NOT early-exit when off_diag_mask is all-False. That branch is
		# data-dependent and differs across DDP ranks. A rank with an all-diagonal batch
		# would skip model forwards and enqueue fewer collectives than its peers.
		# The torch.where masking already zeroes the diagonal contribution.

		# Construct z_t for denoising from t to r
		alpha_t, sigma_t, _, _ = self.interpolant(t_)
		z_t = alpha_t * images + sigma_t * noises

		# Forward average velocity: u_fwd = u(x_t, t, t-r)
		if velocity_data is not None and "u_t_to_r" in velocity_data:
			u_fwd = velocity_data["u_t_to_r"]
		else:
			with torch.no_grad():
				u_fwd = model(z_t, t, h=t-r, **model_kwargs)

		# Compute z_r_estimate using z_t and u_fwd
		z_r_estimate = z_t - time_diff * u_fwd

		# Backward average velocity: u_bwd = u(x_r_estimate, r, r-t)
		u_bwd = model(z_r_estimate, r, h=r-t, **model_kwargs)

		# Compute z_t_estimate using z_r_estimate and u_bwd
		z_t_estimate = z_r_estimate + time_diff * u_bwd

		# Estimated forward instantaneous velocity from z_t_estimate
		pred_v_t_estimate = model(z_t_estimate, t, h=torch.zeros_like(t), **model_kwargs)

		# Forward instantaneous velocity: v_t
		with torch.no_grad():
			pred_v_t = model(
				z_t, t, h=torch.zeros_like(t), **model_kwargs
			)

		# HO-SC-BiFM consistency: pred_v_t should match pred_v_t_estimate
		hoscbifm_error = pred_v_t - pred_v_t_estimate
		hoscbifm_per_sample = self._robust_norm(hoscbifm_error)

		# SC-BiFM consistency: u_fwd should match u_bwd
		scbifm_error = u_fwd - u_bwd
		scbifm_per_sample = self._robust_norm(scbifm_error)

		# Zero out diagonal samples (r == t)
		hoscbifm_per_sample = torch.where(
			off_diag_mask, hoscbifm_per_sample, torch.zeros_like(hoscbifm_per_sample)
		)

		scbifm_per_sample = torch.where(
			off_diag_mask, scbifm_per_sample, torch.zeros_like(scbifm_per_sample)
		)

		# Warmup schedule
		jscbifm_warmup = self._warmup_factor(global_step)
		hoscbifm_warmup = self._warmup_factor(global_step, self.hoscbifm_warmup_steps)
		loss_scbifm = jscbifm_warmup * scbifm_per_sample
		loss_hoscbifm = hoscbifm_warmup * hoscbifm_per_sample

		metrics = {
			"jscbifm_warmup": torch.as_tensor(jscbifm_warmup, device=device),
			"hoscbifm_warmup": torch.as_tensor(hoscbifm_warmup, device=device),
			"loss_jscbifm_scbifm_term_wo_weight": scbifm_per_sample.mean().detach(),
			"loss_jscbifm_scbifm_term": loss_scbifm.mean().detach(),
			"loss_jscbifm_hoscbifm_term_wo_weight": hoscbifm_per_sample.mean().detach(),
			"loss_jscbifm_hoscbifm_term": loss_hoscbifm.mean().detach()
		}
		return loss_scbifm, loss_hoscbifm, metrics

	def __call__(
		self,
		model: torch.nn.Module,
		images: torch.Tensor,
		model_kwargs: dict = None,
		global_step: int = 0,
	) -> tuple:
		"""
		Compute Joint-Self-Consistent BiFM loss.

		Args:
			model (torch.nn.Module): The velocity model to be trained
			images (torch.Tensor): Batch of input images or latents.
			model_kwargs (dict, optional): Additional model keyword arguments
			global_step (int): Current training step for warmup schedule

		Returns:
			loss (torch.Tensor): Per-sample loss values
			metrics (dict): Dictionary of detached metrics for logging
		"""
		# Precomputation
		(
			updated_model_kwargs,
			r, t,
			t_, r_,
			time_diff,
			unconditional_mask, noises
		) = self.precomputation(
			model,
			images,
			model_kwargs
		)

		# Compute MeanFlow loss
		loss_mf, metrics_mf, velocity_data = self.meanflow_loss_fn.meanflow_loss(
			model,
			images,
			updated_model_kwargs,
			r, t,
			t_, r_, time_diff,
			unconditional_mask, noises,
			return_velocity_data=True
		)

		# Compute Joint-Self-Consistent BiFM loss
		loss_scbifm, loss_hoscbifm, metrics_jscbifm = self.jscbifm_loss(
			model,
			images,
			updated_model_kwargs,
			global_step,
			r, t,
			t_, r_, time_diff,
			unconditional_mask, noises,
			velocity_data=velocity_data
		)

		# Compute total loss
		loss = (
			loss_mf
			+ self.w_scbifm_term * loss_scbifm
			+ self.w_hoscbifm_term * loss_hoscbifm
		)
		metrics = {
			**metrics_mf,
			**metrics_jscbifm
		}

		return loss, metrics
