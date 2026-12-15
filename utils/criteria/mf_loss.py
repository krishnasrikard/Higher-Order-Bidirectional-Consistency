"""
Reference: https://github.com/zhuyu-cs/MeanFlow/
"""
# Importing Libraries
import torch
import numpy as np
from .base import BaseSILoss


# MeanFlow Loss
class MeanFlow_Loss(BaseSILoss):
	def __init__(
		self,
		path_type: str = "linear",
		weighting: str = "uniform",
		time_sampler: str = "logit_normal", 
		time_mu: float = -0.4, 
		time_sigma: float = 1.0,
		time_mu_r: float = None,
		time_sigma_r: float = None,
		time_shift: float = 1.0,
		ratio_r_not_equal_t: float = 0.75,
		adaptive_p: float = 1.0,
		label_dropout_prob: float = 0.1,
		cfg_omega: float = 1.0,
		cfg_kappa: float = 0.0,
		cfg_min_t: float = 0.0,
		cfg_max_t: float = 0.8,
		loss_reduction: str = "sum",
	):
		"""
		Compute MeanFlow loss function.

		Args:
			path_type (str): Interpolation path type, "linear" or "cosine"
			weighting (str): Loss weighting strategy, "uniform" or "adaptive"
			time_sampler (str): Time sampling strategy, "uniform" or "logit_normal"
			time_mu (float): Mean for logit_normal time sampling
			time_sigma (float): Std for logit_normal time sampling
			time_mu_r (float): Mean of the r distribution, used by "logit_normal_t_and_r". Falls back to time_mu
			time_sigma_r (float): Std of the r distribution, used by "logit_normal_t_and_r". Falls back to time_sigma
			time_shift (float): SD3's timestep shift applied to the drawn times. One
				leaves them unchanged
			ratio_r_not_equal_t (float): Ratio of samples where r≠t (e.g., 0.75 means 75% of samples have r≠t)
			adaptive_p (float): Power parameter for adaptive weighting (higher means more focus on hard samples)
			label_dropout_prob (float): Probability of dropping out labels for unconditional training
			cfg_omega (float): Omega parameter for CFG velocity mixing (0 means no velocity, 1 means full velocity)
			cfg_kappa (float): Kappa parameter for CFG velocity mixing (0 means no class-cond u, 1 means full class-cond u)
			cfg_min_t (float): Minimum time for CFG to be applied
			cfg_max_t (float): Maximum time for CFG to be applied
			loss_reduction (str): How the per-sample error is reduced over the latent
				dimensions, "sum" or "mean". "sum" is the default and preserves the
				original behaviour. "mean" matches REPA's `mean_flat`, and is what a
				plain flow-matching reproduction needs so that the gradient scale, and
				hence `max_grad_norm`, is comparable to theirs. Mean reduction requires
				uniform weighting.
		"""
		# Assertions
		assert loss_reduction in ("sum", "mean"), \
			f"Unsupported loss_reduction: {loss_reduction}. Expected 'sum' or 'mean'."
		if loss_reduction == "mean":
			assert weighting != "adaptive", \
				"Adaptive weighting is not supported with mean reduction."

		super().__init__(
			path_type=path_type,
			weighting=weighting,
			time_sampler=time_sampler,
			time_mu=time_mu,
			time_sigma=time_sigma,
			time_mu_r=time_mu_r,
			time_sigma_r=time_sigma_r,
			time_shift=time_shift,
			ratio_r_not_equal_t=ratio_r_not_equal_t,
			adaptive_p=adaptive_p,
		)
		
		# Label dropout config for unconditional training
		self.label_dropout_prob = label_dropout_prob
		
		# CFG config
		self.cfg_omega = cfg_omega
		self.cfg_kappa = cfg_kappa
		self.cfg_min_t = cfg_min_t
		self.cfg_max_t = cfg_max_t

		# Reduction over latent dimensions
		self.loss_reduction = loss_reduction

	def weighted_error(self, error: torch.Tensor) -> torch.Tensor:
		"""
		Reduces the prediction error and applies the configured weighting.

		Args:
			error (torch.Tensor): Per-sample prediction error.

		Returns:
			torch.Tensor: Weighted loss for each sample.
		"""
		# Squared error
		squared_error = (error**2).reshape(error.shape[0], -1)
		
		# Reduction
		if self.loss_reduction == "mean":
			loss_mid = torch.mean(squared_error, dim=-1)
		else:
			loss_mid = torch.sum(squared_error, dim=-1)

		# Weighting
		if self.weighting == "adaptive":
			weights = 1.0 / (loss_mid.detach() + 1e-3).pow(self.adaptive_p)
			return weights * loss_mid

		return loss_mid

	def capture_rng_state(self, model: torch.nn.Module, device: torch.device):
		"""
		Snapshots the RNG so the JVP can replay the prediction's dropout masks.

		The prediction and the JVP are two passes, so without this they draw different masks and the target comes from a different thinned network.

		Args:
			model (torch.nn.Module): Model whose training mode decides whether a
				snapshot is needed.
			device (torch.device): Device the forward pass runs on.
		"""
		unwrapped_model = getattr(model, "module", model)
		if not unwrapped_model.training:
			return None

		cpu_state = torch.get_rng_state()
		cuda_state = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
		return cpu_state, cuda_state

	def restore_rng_state(self, rng_state, device: torch.device) -> None:
		"""
		Rewinds the RNG to the snapshot so the next forward redraws the same masks.

		Args:
			rng_state (tuple): Value returned by capture_rng_state, or None.
			device (torch.device): Device the forward pass runs on.
		"""
		if rng_state is None:
			return

		cpu_state, cuda_state = rng_state
		torch.set_rng_state(cpu_state)
		if cuda_state is not None:
			torch.cuda.set_rng_state(cuda_state, device)

	def jvp_target(
		self,
		model: torch.nn.Module,
		z_t: torch.Tensor,
		t: torch.Tensor,
		r: torch.Tensor,
		time_diff: torch.Tensor,
		velocity: torch.Tensor,
		model_kwargs: dict,
	) -> torch.Tensor:
		"""
		Computes the MeanFlow target with the configured model and tangent.

		Args:
			model (torch.nn.Module): Velocity model.
			z_t (torch.Tensor): Interpolated samples.
			t (torch.Tensor): Current time.
			r (torch.Tensor): Interval endpoint.
			time_diff (torch.Tensor): Reshaped interval t minus r.
			velocity (torch.Tensor): Tangent and leading target velocity.
			model_kwargs (dict): Model keyword arguments.

		Returns:
			torch.Tensor: Target average velocity.
		"""
		# Define the differentiated model prediction
		def fn_current(z, cur_t, cur_r):
			unwrapped_model = getattr(model, "module", model)
			u_jvp = unwrapped_model(z, cur_t, h=cur_t - cur_r, **model_kwargs)
			return u_jvp
		
		# Compute the Jacobian-vector product to get du/dt
		# Every caller detaches this target, so no gradient flows back through it.
		# Without no_grad, autograd records a graph that is then discarded.
		primals = (z_t, t, r)
		tangents = (velocity, torch.ones_like(t), torch.zeros_like(r))
		with torch.no_grad():
			_, dudt = torch.func.jvp(fn_current, primals, tangents)

		# Compute the target average velocity using instantaneous velocity and JVP
		u_target = velocity - torch.clamp(time_diff, min=0.0, max=1.0) * dudt

		return u_target

	def meanflow_loss(
		self,

		# Original inputs
		model: torch.nn.Module,
		images: torch.Tensor,
		model_kwargs: dict,

		# Precomputed values
		r: torch.Tensor, t: torch.Tensor,
		t_: torch.Tensor, r_: torch.Tensor, time_diff: torch.Tensor,
		unconditional_mask: torch.Tensor, noises: torch.Tensor,

		# Misc
		return_velocity_data: bool = False
	):
		# Basics
		batch_size = images.shape[0]
		device = images.device

		# Calculate coefficients, interpolated images, and their time derivatives
		alpha_t, sigma_t, d_alpha_t, d_sigma_t = self.interpolant(t_)
		z_t = alpha_t * images + sigma_t * noises
		v_t = d_alpha_t * images + d_sigma_t * noises

		# Predict average velocity.
		# The RNG is snapshotted first so every JVP below redraws these exact
		# dropout masks.
		rng_state = self.capture_rng_state(model, z_t.device)
		u = model(z_t, t, h=t-r, **model_kwargs)

		# Check if CFG should be applied (exclude unconditional samples)
		cfg_time_mask = (t >= self.cfg_min_t) & (t <= self.cfg_max_t) & (~unconditional_mask)

		if self.label_dropout_prob > 0 and model_kwargs.get('y') is not None and cfg_time_mask.any():
			# Split samples into CFG and non-CFG
			cfg_indices = torch.where(cfg_time_mask)[0]
			no_cfg_indices = torch.where(~cfg_time_mask)[0]

			# Initialize u_target
			u_target = torch.zeros_like(v_t)

			# Process CFG samples
			if len(cfg_indices) > 0:
				# Get the subset of data for CFG samples
				cfg_z_t = z_t[cfg_indices]
				cfg_v_t = v_t[cfg_indices]
				cfg_r = r[cfg_indices]
				cfg_t = t[cfg_indices]
				cfg_time_diff = time_diff[cfg_indices]

				# Prepare model_kwargs for CFG samples
				cfg_kwargs = {}
				for k, v in model_kwargs.items():
					if torch.is_tensor(v) and v.shape[0] == batch_size:
						cfg_kwargs[k] = v[cfg_indices]
					else:
						cfg_kwargs[k] = v
				
				# Compute labels for CFG: duplicate the batch and set the second half to unconditional (num_classes)
				cfg_y = cfg_kwargs.get('y')
				unwrapped_model = getattr(model, "module", model)
				num_classes = unwrapped_model.num_classes
				
				# Duplicate the batch for CFG: one copy with original labels and one copy with unconditional labels
				cfg_z_t_batch = torch.cat([cfg_z_t, cfg_z_t], dim=0)
				cfg_t_batch = torch.cat([cfg_t, cfg_t], dim=0)
				cfg_h_batch = torch.cat(
					[torch.zeros_like(cfg_t), torch.zeros_like(cfg_t)
				], dim=0)
				cfg_y_batch = torch.cat([cfg_y, torch.full_like(cfg_y, num_classes)], dim=0)

				cfg_combined_kwargs = cfg_kwargs.copy()
				cfg_combined_kwargs['y'] = cfg_y_batch

				# Compute CFG velocities
				with torch.no_grad():
					# Predicted average velocity for both conditional and unconditional inputs
					cfg_combined_u_at_t = model(
						cfg_z_t_batch,
						cfg_t_batch,
						h=cfg_h_batch,
						**cfg_combined_kwargs
					)

					# Split the combined predictions back into conditional and unconditional parts
					cfg_u_cond_at_t, cfg_u_uncond_at_t = torch.chunk(cfg_combined_u_at_t, 2, dim=0)
					
					# Mix the velocities according to CFG parameters
					cfg_v_tilde = (
						self.cfg_omega * cfg_v_t + 
						self.cfg_kappa * cfg_u_cond_at_t + 
						(1 - self.cfg_omega - self.cfg_kappa) * cfg_u_uncond_at_t
					)
				
				# Compute JVP with CFG velocity
				self.restore_rng_state(rng_state, z_t.device)
				cfg_u_target = self.jvp_target(
					model = model,
					z_t = cfg_z_t,
					t = cfg_t,
					r = cfg_r,
					time_diff = cfg_time_diff,
					velocity = cfg_v_tilde,
					model_kwargs = cfg_kwargs
				)
				u_target[cfg_indices] = cfg_u_target

			# Process non-CFG samples (including unconditional ones)
			if len(no_cfg_indices) > 0:
				# Get the subset of data for non-CFG samples
				no_cfg_z_t = z_t[no_cfg_indices]
				no_cfg_v_t = v_t[no_cfg_indices]
				no_cfg_r = r[no_cfg_indices]
				no_cfg_t = t[no_cfg_indices]
				no_cfg_time_diff = time_diff[no_cfg_indices]
				
				# Prepare model_kwargs for CFG samples
				no_cfg_kwargs = {}
				for k, v in model_kwargs.items():
					if torch.is_tensor(v) and v.shape[0] == batch_size:
						no_cfg_kwargs[k] = v[no_cfg_indices]
					else:
						no_cfg_kwargs[k] = v
				
				# Compute JVP with non-CFG velocity
				self.restore_rng_state(rng_state, z_t.device)
				no_cfg_u_target = self.jvp_target(
					model = model,
					z_t = no_cfg_z_t,
					t = no_cfg_t,
					r = no_cfg_r,
					time_diff = no_cfg_time_diff,
					velocity = no_cfg_v_t,
					model_kwargs = no_cfg_kwargs,
				)
				u_target[no_cfg_indices] = no_cfg_u_target
		else:
			# No labels or no CFG applicable samples, use standard JVP
			self.restore_rng_state(rng_state, z_t.device)
			u_target = self.jvp_target(
				model = model, 
				z_t = z_t, 
				t = t, 
				r = r, 
				time_diff = time_diff, 
				velocity = v_t, 
				model_kwargs = model_kwargs
			)

		# Compute the error between predicted and target average velocity
		# Detach the target to prevent gradient flow
		error = u - u_target.detach()
		loss = self.weighted_error(error)

		metrics = {
			'loss_meanflow_wo_weight': torch.mean((error**2)).detach(),
			'loss_meanflow': loss.mean().detach()
		}

		if return_velocity_data:
			return loss, metrics, {"u_t_to_r": u.detach()}
		else:
			return loss, metrics


	def __call__(
		self,
		model: torch.nn.Module,
		images: torch.Tensor,
		model_kwargs: dict = None,
		global_step: int = 0,
	):
		"""
		Compute MeanFlow loss.
		Args:
			model (torch.nn.Module): The velocity model to be trained
			images (torch.Tensor): Batch of input images or latents.
			model_kwargs (dict, optional): Additional keyword arguments for the model (e.g., labels)
			global_step (int, optional): Current training step for scheduling (Default: 0)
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
		loss, metrics = self.meanflow_loss(
			model,
			images,
			updated_model_kwargs,
			r, t,
			t_, r_, time_diff,
			unconditional_mask, noises
		)

		return loss, metrics
