"""
Reference: https://arxiv.org/abs/2603.24942, Algorithms 1 and 2
"""
# Importing Libraries	
import torch

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

# Sampling Function
@torch.no_grad()
def sd3_sampler(
	model: any, 
	latents: torch.Tensor, 
	encoder_hidden_states: torch.Tensor=None, 
	pooled_projections: torch.Tensor=None, 
	null_encoder_hidden_states: torch.Tensor=None, 
	null_pooled_projections: torch.Tensor=None, 
	cfg_scale: float=1.0,
	num_steps: int=1,
	guidance: float=None,
	time_shift: float=1.0,
	**kwargs
):
	"""
	SD3 MeanFlow sampler supporting both single-step and multi-step text-to-image
	generation.
	Based on Eq.(12): z_r = z_t - (t-r)u(z_t, t, t-r)
	- SD3 reads a joint and a pooled text embedding, not a single context tensor.
	- The null branch for classifier-free guidance is the SD3 embedding of the empty
	  string.

	For single-step: z_0 = z_1 - u(z_1, 1, 1)
	For multi-step: iteratively apply the Eq.(12) with intermediate steps

	Args:
		model (any): SD3 MeanFlow model
		latents (torch.Tensor): Latent samples
		encoder_hidden_states (torch.Tensor, optional): Joint text embedding of shape
			(B, L, 4096). Defaults to None (unconditional generation).
		pooled_projections (torch.Tensor, optional): Pooled text embedding of shape
			(B, 2048).
		null_encoder_hidden_states (torch.Tensor, optional): Null joint embedding used
			as the unconditional branch for CFG. Required when cfg_scale > 1.
		null_pooled_projections (torch.Tensor, optional): Null pooled embedding used as
			the unconditional branch for CFG. Required when cfg_scale > 1.
		cfg_scale (float): Classifier-free guidance scale.
		num_steps (int): Number of sampling steps
		guidance (float): Guidance scale w read by a guidance-conditioned student.
			None for a model without a guidance embedding.
		time_shift (float): SD3's timestep shift of the multi-step grid. One keeps the
			grid even.
		**kwargs: Additional arguments
	"""
	# Get batch size and device
	batch_size = latents.shape[0]
	device = latents.device

	# Assertions
	assert guidance is None or cfg_scale == 1.0, \
		"A guidance-conditioned student takes guidance or cfg_scale above 1, not both"

	# Guidance scale for a guidance-conditioned student
	w = None
	if guidance is not None:
		w = torch.full((batch_size,), float(guidance), device=device)

	# Prepare for CFG if needed
	do_cfg = (
		encoder_hidden_states is not None
		and null_encoder_hidden_states is not None
		and cfg_scale > 1.0
	)
	if do_cfg:
		# Match the null embedding to the conditional batch shape
		null_batch = null_encoder_hidden_states.shape[0]
		assert null_batch == batch_size, \
			f"null context batch {null_batch} must match latents batch {batch_size}"
	
	# Sampling
	if num_steps == 1:
		# Single-Step Sampling
		r = torch.zeros(batch_size, device=device)
		t = torch.ones(batch_size, device=device)
		h = t - r

		if do_cfg:
			z_combined = torch.cat([latents, latents], dim=0)
			t_combined = torch.cat([t, t], dim=0)
			h_combined = torch.cat([h, h], dim=0)
			encoder_hidden_states_combined = torch.cat(
				[encoder_hidden_states, null_encoder_hidden_states], dim=0
			)
			pooled_projections_combined = torch.cat(
				[pooled_projections, null_pooled_projections], dim=0
			)

			u_combined = model(
				z_combined, t_combined, h=h_combined,
				encoder_hidden_states=encoder_hidden_states_combined,
				pooled_projections=pooled_projections_combined
			)
			u_cond, u_uncond = u_combined.chunk(2, dim=0)

			u = u_uncond + cfg_scale * (u_cond - u_uncond)
		else:
			u = model(
				latents, t, h=h,
				encoder_hidden_states=encoder_hidden_states,
				pooled_projections=pooled_projections,
				w=w
			)

		# x_0 = x_1 - u(x_1, t=1, h=1)
		x0 = latents - u
	else:
		# Multi-Step Sampling
		z = latents
		time_steps = torch.linspace(1, 0, num_steps + 1, device=device)

		# SD3's timestep shift, which puts smaller steps at the noisy end
		time_steps = time_shift * time_steps / (1 + (time_shift - 1) * time_steps)
		for i in range(num_steps):
			# Get current and next time steps
			t_cur = time_steps[i]
			t_next = time_steps[i + 1]
			t = torch.full((batch_size,), t_cur, device=device)
			h = torch.full((batch_size,), t_cur - t_next, device=device)

			if do_cfg:
				z_combined = torch.cat([z, z], dim=0)
				t_combined = torch.cat([t, t], dim=0)
				h_combined = torch.cat([h, h], dim=0)
				encoder_hidden_states_combined = torch.cat(
					[encoder_hidden_states, null_encoder_hidden_states], dim=0
				)
				pooled_projections_combined = torch.cat(
					[pooled_projections, null_pooled_projections], dim=0
				)

				# Get MeanFlow predictions
				u_combined = model(
					z_combined, t_combined, h=h_combined,
					encoder_hidden_states=encoder_hidden_states_combined,
					pooled_projections=pooled_projections_combined
				)
				u_cond, u_uncond = u_combined.chunk(2, dim=0)

				# Apply CFG
				u = u_uncond + cfg_scale * (u_cond - u_uncond)
			else:
				u = model(
					z, t, h=h,
					encoder_hidden_states=encoder_hidden_states,
					pooled_projections=pooled_projections,
					w=w
				)

			# Assuming r = t_next and t = t_cur
			# Update z: z_r = z_t - (t-r)*u(z_t, t, t-r)
			z = z - (t_cur - t_next) * u
		
		# Final estimate
		x0 = z
	
	return x0