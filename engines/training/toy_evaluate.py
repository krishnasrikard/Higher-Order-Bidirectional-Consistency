"""
Samples a toy run: generation and the inversion round trip.
"""
# Importing Libraries
import numpy as np

import torch

import os, sys, warnings
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
warnings.filterwarnings("ignore")
from models.toy_mlp import MLP
from data.toy import sample_2d


# Integrate the Sampler
@torch.no_grad()
def integrate(
	model: torch.nn.Module,
	z: torch.Tensor,
	t_start: float,
	t_end: float,
	num_steps: int,
	model_kwargs: dict,
) -> torch.Tensor:
	"""
	Integrates from t_start to t_end with z = z - (t_cur - t_next) * u.

	Args:
		model (torch.nn.Module): Average-velocity model.
		z (torch.Tensor): Starting state.
		t_start (float): Starting time, 1.0 to generate and 0.0 to invert.
		t_end (float): Final time.
		num_steps (int): Number of steps.
		model_kwargs (dict): Extra model inputs, such as class labels y.

	Returns:
		torch.Tensor: The state at t_end.
	"""
	# Time steps
	batch_size = z.shape[0]
	times = torch.linspace(t_start, t_end, num_steps + 1, device=z.device)

	for index in range(num_steps):
		# Time and interval of this step
		t_cur, t_next = times[index], times[index + 1]
		t = torch.full((batch_size,), float(t_cur), device=z.device)
		h = torch.full_like(t, float(t_cur - t_next))

		# Step
		z = z - (t_cur - t_next) * model(z, t, h=h, **model_kwargs)

	return z


def main(args: dict) -> None:
	"""
	Generates, inverts and reconstructs points with the EMA weights of one toy run, and
	writes them to samples.npz beside the weights.

	Args:
		args (dict): Toy config, as in configs/train/toy/toy.yaml.

	Returns:
		None: The points are saved to samples.npz.
	"""
	# Parameters in config file
	experiment_name = args.get("experiment_name")
	target = args["data"]["target"]
	model_name = args["model"]["model_name"]
	model_arguments = args["model"]["model_arguments"]
	run_dir = os.path.join(args["checkpoints"]["checkpoint_dir"], experiment_name)
	seed = args["optimization"]["seed"]
	nfe_list = args["evaluation"]["nfe_list"]
	num_points = args["evaluation"]["eval_samples"]

	# Device
	if torch.cuda.is_available():
		device = torch.device("cuda")
	else:
		device = torch.device("cpu")

	# Model
	if model_name == "MLP":
		ema = MLP(**model_arguments)
	else:
		assert False, f"Unknown toy model {model_name!r}"
	state = torch.load(
		os.path.join(run_dir, "weights.pt"), map_location="cpu", weights_only=True
	)
	ema.load_state_dict(state["ema"])
	ema = ema.to(device).eval()

	# Real points to invert, and the noise to generate from
	generator = torch.Generator().manual_seed(seed + 1000)
	data, labels = sample_2d(target, num_points, generator, device)
	noise = torch.randn(num_points, 2, 1, 1, generator=generator).to(device)

	# Class labels for a conditional model
	model_kwargs = {}
	if model_arguments["num_classes"] > 0:
		model_kwargs = {"y": labels}

	# Generate, invert and reconstruct at each number of steps
	points = {"data": data.reshape(num_points, 2).cpu().numpy()}
	for nfe in nfe_list:
		# Generate
		generated = integrate(ema, noise, 1.0, 0.0, nfe, model_kwargs)

		# Invert, then reconstruct the inverted points
		inverted = integrate(ema, data, 0.0, 1.0, nfe, model_kwargs)
		reconstructed = integrate(ema, inverted, 1.0, 0.0, nfe, model_kwargs)

		# Points of this number of steps
		points[f"generated_{nfe}"] = generated.reshape(-1, 2).cpu().numpy()
		points[f"inverted_{nfe}"] = inverted.reshape(-1, 2).cpu().numpy()
		points[f"reconstructed_{nfe}"] = reconstructed.reshape(-1, 2).cpu().numpy()

	# Save
	np.savez_compressed(os.path.join(run_dir, "samples.npz"), **points)
