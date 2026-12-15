"""
RF-Inversion (Rout et al., ICLR 2025, Eq. 8 and Alg. 2) for average-velocity models.
Reference: https://github.com/LituRout/RF-Inversion at commit 7692b96
"""
# Importing Libraries
from typing import Callable

import torch


# Controlled inversion
def rf_invert(
	velocity: Callable, y_0: torch.Tensor, y_1: torch.Tensor, sigmas: torch.Tensor,
	gamma: float, start: int,
) -> torch.Tensor:
	"""
	Inverts from the data up to sigmas[start] on the reversed generation grid, pulled
	toward y_1 with weight gamma. The authors step at times i / (M + 1) instead.

	Args:
		velocity (Callable): velocity(z, t, h), the average velocity over interval h.
		y_0 (torch.Tensor): Clean latents (B, C, H, W).
		y_1 (torch.Tensor): Noise of the same shape.
		sigmas (torch.Tensor): Generation grid from 1 down to 0, length N + 1.
		gamma (float): Controller weight. 0 keeps the model's own inversion.
		start (int): Step where generation starts. 0 inverts all the way to noise.

	Returns:
		torch.Tensor: Inverted latents at sigmas[start].
	"""
	# Assertions
	n_steps = len(sigmas) - 1
	assert float(sigmas[-1]) == 0.0 and 0 <= start < n_steps, (sigmas, start)

	# Start from the data
	b = y_0.shape[0]
	latents = y_0

	# Steps toward noise, from the last generation step back to start
	for i in range(n_steps, start, -1):
		# Velocity over the step from sigmas[i] up to sigmas[i - 1]
		t_i, dt = sigmas[i], sigmas[i - 1] - sigmas[i]
		h = (-dt).reshape(1).repeat(b)
		u = velocity(latents, t_i.reshape(1).repeat(b), h).float()

		# Controller toward y_1
		u_hat = u + gamma * ((y_1 - latents) / (1 - t_i) - u)

		# Step
		latents = latents + u_hat * dt
	return latents


# Controlled generation
def rf_generate(
	velocity: Callable, latents: torch.Tensor, y_0: torch.Tensor, sigmas: torch.Tensor,
	eta: float, start: int, stop: int,
) -> torch.Tensor:
	"""
	Generates from sigmas[start] to 0, pulled toward y_0 with weight eta on steps start
	to stop.

	Args:
		velocity (Callable): velocity(z, t, h), the average velocity over interval h.
		latents (torch.Tensor): Inverted latents at sigmas[start] (B, C, H, W).
		y_0 (torch.Tensor): Clean source latents of the same shape.
		sigmas (torch.Tensor): Generation grid from 1 down to 0, length N + 1.
		eta (float): Controller weight. 0 keeps the model's own generation.
		start (int): First generation step.
		stop (int): The controller acts on steps start <= i < stop.

	Returns:
		torch.Tensor: Edited latents at sigma 0.
	"""
	# Assertions
	n_steps = len(sigmas) - 1
	assert float(sigmas[-1]) == 0.0 and 0 <= start <= stop <= n_steps, (sigmas, stop)

	# Batch-Size
	b = latents.shape[0]

	# Steps toward the data
	for i in range(start, n_steps):
		# Velocity over this step
		sigma = sigmas[i]
		h = (sigmas[i] - sigmas[i + 1]).reshape(1).repeat(b)
		v = -velocity(latents, sigma.reshape(1).repeat(b), h).float()

		# Controller weight, eta on the edit steps only
		eta_i = 0.0
		if i < stop:
			eta_i = eta

		# Controller toward y_0
		v_hat = v + eta_i * ((y_0 - latents) / sigma - v)

		# Step
		latents = latents + v_hat * (sigmas[i] - sigmas[i + 1])
	return latents
