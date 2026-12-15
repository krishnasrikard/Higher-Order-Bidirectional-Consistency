# Importing Libraries
import numpy as np
from PIL import Image
import torch
from torchmetrics.image.kid import KernelInceptionDistance

import os, sys, json


def main(args: dict) -> None:
	"""
	Scores the stroke L2 and KID of one stroke-to-image run, per LSUN set.

	Args:
		args (dict): Run folder.

	Returns:
		None: The L2 and KID of each set are saved to scores.json in the run folder.
	"""
	# ----------------------------------------------------------------------- #
	# Parameters
	# ----------------------------------------------------------------------- #

	# Basic
	run_dir = args.get("run_dir")
	output = os.path.join(run_dir, "scores.json")
	assert not os.path.exists(output), f"Exists: {output}"

	# Real LSUN images
	real_dir = "samples/sd3/stroke_to_image/data"

	# Device
	device = torch.device("cuda:0")

	# Stroke L2 and image of every output
	rows = json.load(open(os.path.join(run_dir, "l2.json")))

	# ----------------------------------------------------------------------- #
	# L2 and KID per Set
	# ----------------------------------------------------------------------- #

	# Each LSUN set
	scores = {}
	for kind in ("bedroom", "church"):
		# Rows of the set
		values, paths = [], []
		for row in rows:
			if row["set"] == kind:
				values.append(row["l2"])
				paths.append(os.path.join(run_dir, "images", row["image"]))

		# Assertions
		assert len(values) == 300, (kind, len(values))

		# The 300 real images of the set
		real = []
		for index in range(300):
			image = Image.open(f"{real_dir}/{kind}/real/{index:03d}.png")
			real.append(np.array(image.convert("RGB")))
		real = np.stack(real)
		assert real.shape == (300, 256, 256, 3), real.shape

		# Outputs at 256 px
		fake = []
		for path in paths:
			image = Image.open(path).convert("RGB")
			if image.size != (256, 256):
				image = image.resize((256, 256), Image.LANCZOS)
			fake.append(np.array(image))
		fake = np.stack(fake)

		# KID with subset size 100 and seed 0
		torch.manual_seed(0)
		kid = KernelInceptionDistance(subset_size=100, normalize=False).to(device)
		kid.update(torch.from_numpy(real).permute(0, 3, 1, 2).to(device), real=True)
		kid.update(torch.from_numpy(fake).permute(0, 3, 1, 2).to(device), real=False)
		kid_mean, kid_std = [float(value) for value in kid.compute()]

		# Scores of the set
		scores[kind] = {
			"l2": float(np.mean(values)), "kid": kid_mean, "kid_std": kid_std,
		}
		print (kind, json.dumps(scores[kind]), flush=True)

	# Save
	json.dump(scores, open(output, "x"), indent="\t")
	print ("saved", output)


# Main Execution
if __name__ == "__main__":
	# Arguments: run folder
	args = {"run_dir": sys.argv[1]}
	main(args)
