# Importing Libraries
import torch
from .base import BaseSILoss
from .mf_loss import MeanFlow_Loss


# Joint BiFM Loss
class JBiFM_Loss(BaseSILoss):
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
		w_bifm_term: float = 1.0,
		w_hobifm_term: float = 1.0,
		jbifm_norm_p: float = 1.0,
		jbifm_norm_eps: float = 0.01,
		jbifm_warmup_steps: int = 10000,
		hobifm_warmup_steps: int = None,
		cfg_omega: float = 1.0,
		cfg_kappa: float = 0.0,
		cfg_min_t: float = 0.0,
		cfg_max_t: float = 0.8,
		loss_reduction: str = "sum",
	):
		"""
		Compute Joint BiFM loss function.

		Args:
			path_type (str): Interpolation path type, "linear" or "cosine"
			weighting (str): Loss weighting strategy, "uniform" or "adaptive"
			time_sampler (str): Time sampling strategy, "uniform" or "logit_normal"
			time_mu (float): Mean for logit_normal time sampling
			time_sigma (float): Std for logit_normal time sampling
			time_mu_r (float): Mean of the r distribution, used by "logit_normal_t_and_r". Falls back to time_mu
			time_sigma_r (float): Std of the r distribution, used by "logit_normal_t_and_r". Falls back to time_sigma
			ratio_r_not_equal_t (float): Ratio of samples where r≠t (e.g., 0.75 means 75% of samples have r≠t)
			adaptive_p (float): Power parameter for adaptive weighting (higher means more focus on hard samples)
			label_dropout_prob (float): Probability of dropping out labels for unconditional training
			w_bifm_term (float): Weight for the BiFM consistency loss
			w_hobifm_term (float): Weight for the HighOrder BiFM consistency loss
			jbifm_norm_p (float): Robust Lp norm exponent (0=squared L2, 1=smooth L1/Pseudo-Huber, 2=squared L2)
			jbifm_norm_eps (float): Epsilon for numerical stability in Lp norm when p < 2
			jbifm_warmup_steps (int): Number of steps to warmup the Joint BiFM loss weight
			hobifm_warmup_steps (int): Warmup steps of the HO term alone. None uses jbifm_warmup_steps
			cfg_omega (float): Omega parameter for CFG velocity mixing (0 means no velocity, 1 means full velocity)
			cfg_kappa (float): Kappa parameter for CFG velocity mixing (0 means no class-cond u, 1 means full class-cond u)
			cfg_min_t (float): Minimum time for CFG to be applied
			cfg_max_t (float): Maximum time for CFG to be applied
			loss_reduction (str): How the per-sample error is reduced over latent dimensions in
				the MeanFlow sub-loss, "sum" or "mean". Forwarded to MeanFlow_Loss.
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
		
		# Joint BiFM consistency loss config
		self.w_bifm_term = float(w_bifm_term)
		self.w_hobifm_term = float(w_hobifm_term)
		self.jbifm_norm_p = float(jbifm_norm_p)
		self.jbifm_norm_eps = float(jbifm_norm_eps)
		self.jbifm_warmup_steps = int(jbifm_warmup_steps)
		self.hobifm_warmup_steps = self.jbifm_warmup_steps if hobifm_warmup_steps is None else int(hobifm_warmup_steps)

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
		Robust Lp norm applied element-wise: sum (e_i^2 + eps)^(p/2) per sample.

		Args:
			error (torch.Tensor): Element-wise error tensor (B, C, H, W)
		Returns:
			torch.Tensor: Per-sample loss (B,)
		"""
		flattened_error = error.reshape(error.shape[0], -1)
		if self.jbifm_norm_p == 0.0:
			final_error = torch.mean(flattened_error ** 2, dim=-1)
		else:
			final_error = torch.mean(
				(flattened_error ** 2 + self.jbifm_norm_eps) ** (self.jbifm_norm_p / 2.0)
				, dim=-1
			)

		return final_error

	def _warmup_factor(self, step, warmup_steps=None):
		"""
		Compute warmup factor for Joint BiFM consistency loss.
		Ramps linearly from 0 to 1 over warmup_steps, by default self.jbifm_warmup_steps.

		A tensor step stays a tensor. torch.compile guards on a Python int or float by
		value, which rebuilds the graph on every step.

		Args:
			step (int or torch.Tensor): Current training step.
			warmup_steps (int, optional): Warmup length. None uses self.jbifm_warmup_steps.

		Returns:
			float or torch.Tensor: Warmup factor in [0, 1].
		"""
		if warmup_steps is None:
			warmup_steps = self.jbifm_warmup_steps

		if warmup_steps <= 0:
			return 1.0

		if torch.is_tensor(step):
			return torch.clamp(step / warmup_steps, max=1.0)

		return min(step / warmup_steps, 1.0)

	def jbifm_loss(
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
		velocity_data: dict = None
	):
		"""
		Compute Joint BiFM bidirectional consistency loss (Eq. 11 from the paper).

		Args:
			model (torch.nn.Module): MeanFlow model with signature model(x, t, h, y=labels), where t is the current time and h = t - r is the interval
			images (torch.Tensor): Batch of input images (x_0)
			model_kwargs (dict): Additional keyword arguments for the model
			global_step (int): Current training step for warmup schedule
			r (torch.Tensor): Start time steps (B,)
			t (torch.Tensor): End time steps (B,)
			t_ (torch.Tensor): End time steps reshaped (B, 1, 1, 1)
			r_ (torch.Tensor): Start time steps reshaped (B, 1, 1, 1)
			time_diff (torch.Tensor): t_ - r_ (B, 1, 1, 1)
			unconditional_mask (torch.Tensor): Boolean mask for unconditional samples (B,)
			noises (torch.Tensor): Noise samples (same as used for z_t in MeanFlow loss)
			velocity_data (dict, optional): Dictionary containing predicted average velocity from MeanFlow loss.
				Expected keys: "u_t_to_r" (forward velocity)
		Returns:
			loss (torch.Tensor): Per-sample BiFM loss values (B,)
			metrics (dict): Dictionary of detached metrics for logging
		"""
		# Basics
		batch_size = images.shape[0]
		device = images.device

		# Identify off-diagonal samples (r != t). Diagonal samples carry no
		# bidirectional signal and are zeroed out below via torch.where.
		off_diag_mask = (t != r)

		# Early exit if no off-diagonal samples
		# NOTE: Do NOT early-exit when off_diag_mask is all-False. That branch is
		# data-dependent and differs across DDP ranks (each rank draws its own r,t):
		# a rank with an all-diagonal batch would skip the model forward(s) below,
		# enqueueing fewer NCCL collectives than its peers -> collective desync ->
		# NCCL timeout/hang. The forwards are cheap and the torch.where masking
		# already zeroes the diagonal contribution, so we always run them.

		# Construct z_t and z_r on the same interpolation path (same images, same noises)
		alpha_t, sigma_t, _, _ = self.interpolant(t_)
		z_t = alpha_t * images + sigma_t * noises

		alpha_r, sigma_r, _, _ = self.interpolant(r_)
		z_r = alpha_r * images + sigma_r * noises

		# Forward average velocity: u_fwd = u_{t -> r} = u(x_t, t, t-r)
		if velocity_data is not None and "u_t_to_r" in velocity_data:
			u_fwd = velocity_data["u_t_to_r"]
		else:
			with torch.no_grad():
				u_fwd = model(z_t, t, h=t-r, **model_kwargs)

		# Backward average velocity: u_bwd = u_{r -> t} = u(x_r, r, r-t)
		u_bwd = model(z_r, r, h=r-t, **model_kwargs)

		# Compute z_t_estimate using z_r and u_bwd
		z_t_estimate = z_r - (-time_diff) * u_bwd

		# Estimated forward instantaneous velocity from z_t_estimate
		pred_v_t_estimate = model(z_t_estimate, t, h=torch.zeros_like(t), **model_kwargs)

		# Forward instantaneous velocity: v_t
		with torch.no_grad():
			pred_v_t = model(z_t, t, h=torch.zeros_like(t), **model_kwargs)

		# HO-BiFM consistency (Eq. 11): pred_v_t should be approximately pred_v_t_estimate
		# D(pred_v_t, pred_v_t_estimate) using robust Lp norm
		hobifm_error = pred_v_t - pred_v_t_estimate
		hobifm_per_sample = self._robust_norm(hobifm_error)

		# BiFM consistency (Eq. 11): u_fwd should be approximately u_bwd
		# D(u_fwd, u_bwd) using robust Lp norm
		bifm_error = u_fwd - u_bwd
		bifm_per_sample = self._robust_norm(bifm_error)

		# Zero out diagonal samples (r == t)
		hobifm_per_sample = torch.where(
			off_diag_mask, hobifm_per_sample, torch.zeros_like(hobifm_per_sample)
		)

		bifm_per_sample = torch.where(
			off_diag_mask, bifm_per_sample, torch.zeros_like(bifm_per_sample)
		)

		# Warmup schedule, one per term
		jbifm_warmup = self._warmup_factor(global_step)
		hobifm_warmup = self._warmup_factor(global_step, self.hobifm_warmup_steps)
		loss_hobifm = hobifm_warmup * hobifm_per_sample
		loss_bifm = jbifm_warmup * bifm_per_sample

		metrics = {
			"jbifm_warmup": torch.as_tensor(jbifm_warmup, device=device),
			"hobifm_warmup": torch.as_tensor(hobifm_warmup, device=device),
			"loss_jbifm_bifm_term_wo_weight": bifm_per_sample.mean().detach(),
			"loss_jbifm_bifm_term": loss_bifm.mean().detach(),
			"loss_jbifm_hobifm_term_wo_weight": hobifm_per_sample.mean().detach(),
			"loss_jbifm_hobifm_term": loss_hobifm.mean().detach()
		}
		return loss_bifm, loss_hobifm, metrics


	def __call__(
		self,
		model: torch.nn.Module,
		images: torch.Tensor,
		model_kwargs: dict = None,
		global_step: int = 0,
	):
		"""
		Compute Joint BiFM loss.
		Args:
			model (torch.nn.Module): The velocity model to be trained
			images (torch.Tensor): Batch of input images or latents.
			model_kwargs (dict, optional): Additional keyword arguments for the model (e.g., labels)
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
		
		# Compute Joint BiFM loss
		loss_bifm, loss_hobifm, metrics_jbifm = self.jbifm_loss(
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
		loss = loss_mf + self.w_bifm_term * loss_bifm + self.w_hobifm_term * loss_hobifm
		metrics = {
			**metrics_mf,
			**metrics_jbifm
		}
		
		return loss, metrics