"""
Reference: https://github.com/zhuyu-cs/MeanFlow/
"""
# Importing Libraries	
import torch

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../../..")))

# Sampling Function
@torch.no_grad()
def meanflow_sampler(
	model: any, 
	latents: torch.Tensor, 
	y: torch.Tensor, 
	cfg_scale: float=1.0,
	num_steps: int=1, 
	**kwargs
):
	"""
	MeanFlow sampler supporting both single-step and multi-step generation.
	Based on Eq.(12): z_r = z_t - (t-r)u(z_t, t, t-r)
	For single-step: z_0 = z_1 - u(z_1, 1, 1)
	For multi-step: iteratively apply the Eq.(12) with intermediate steps

	Args:
		model (any): MeanFlow model
		latents (torch.Tensor): Latent samples
		y (torch.Tensor): Class labels.
		cfg_scale (float): Classifier-free guidance scale.
		num_steps (int): Number of sampling steps
		**kwargs: Additional arguments
	"""
	# Get batch size and device
	batch_size = latents.shape[0]
	device = latents.device
	
	# Prepare for CFG if needed
	do_cfg = cfg_scale > 1.0
	if do_cfg:
		if hasattr(model, 'module'):  # DDP
			num_classes = model.module.num_classes
		else:
			num_classes = model.num_classes
		null_y = torch.full_like(y, num_classes)
	
	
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
			y_combined = torch.cat([y, null_y], dim=0)

			u_combined = model(z_combined, t_combined, h=h_combined, y=y_combined)
			u_cond, u_uncond = u_combined.chunk(2, dim=0)

			u = u_uncond + cfg_scale * (u_cond - u_uncond)
		else:
			u = model(latents, t, h=h, y=y)

		# x_0 = x_1 - u(x_1, t=1, h=1)
		x0 = latents - u
	else:
		# Multi-Step Sampling
		z = latents
		time_steps = torch.linspace(1, 0, num_steps + 1, device=device)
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
				y_combined = torch.cat([y, null_y], dim=0)

				# Get MeanFlow predictions
				u_combined = model(z_combined, t_combined, h=h_combined, y=y_combined)
				u_cond, u_uncond = u_combined.chunk(2, dim=0)

				# Apply CFG
				u = u_uncond + cfg_scale * (u_cond - u_uncond)
			else:
				u = model(z, t, h=h, y=y)

			# Assuming r = t_next and t = t_cur
			# Update z: z_r = z_t - (t-r)*u(z_t, t, t-r)
			z = z - (t_cur - t_next) * u
		
		# Final estimate
		x0 = z
	
	return x0