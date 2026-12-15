# Importing Libraries
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

import os, sys


def draw_blocks(
	blocks: list, columns: list, rows: list, runs_dir: str, path: str
) -> None:
	"""
	Draws one block of panels per target, with a column per objective and a row per
	kind of points. Round-trip points that land farther from their data point than a
	tenth of the data width are drawn in black.

	Args:
		blocks (list): (condition, target, title) per block, left to right.
		columns (list): (objective, label) per column, left to right.
		rows (list): (kind, steps, label, color) per row, top to bottom.
		runs_dir (str): Folder of the toy runs.
		path (str): Output PNG path, which must not exist yet.

	Returns:
		None: The figure is saved to path.
	"""
	# Assertions
	assert not os.path.exists(path), f"Figure exists: {path}"

	# Points per panel, and marker sizes in points squared
	num_points, grey_size, point_size, far_size = 2000, 0.25, 0.35, 0.6

	# Page width, margins and gaps, in inches
	width, label_width, right_margin = 6.875, 0.78, 0.02
	header, bottom, space, block_gap = 0.34, 0.02, 0.05, 0.12

	# Side of a square panel, width of a block and height of the figure, in inches
	panels = len(blocks) * len(columns) + space * len(blocks) * (len(columns) - 1)
	panel = (width - label_width - right_margin - block_gap) / panels
	block_width = (len(columns) + space * (len(columns) - 1)) * panel
	height = header + bottom + (len(rows) + space * (len(rows) - 1)) * panel

	# Figure, and the generator of the subsample
	figure = plt.figure(figsize=(width, height))
	rng = np.random.default_rng(0)

	for block, (cond, target, title) in enumerate(blocks):
		# Points of every objective on this target
		samples = {}
		for method, _ in columns:
			run = f"{runs_dir}/{cond}/{target}/{method}"
			samples[method] = np.load(f"{run}/samples.npz")

		# Data points, the same in every run of the target
		data = samples[columns[0][0]]["data"]
		for method, _ in columns:
			assert np.allclose(samples[method]["data"], data), (target, method)

		# Subsample of the points
		subsample = rng.choice(len(data), size=num_points, replace=False)

		# Far distance, and square limits with a margin, from all the data
		low, high = data.min(axis=0), data.max(axis=0)
		far_distance = 0.1 * (high - low).max()
		margin = 0.12 * (high - low)
		low, high = low - margin, high + margin
		center, half = (low + high) / 2, (high - low).max() / 2
		low, high = center - half, center + half

		# Left edge of the block, in inches
		block_x = label_width + block * (block_width + block_gap)

		for row, (kind, steps, row_label, color) in enumerate(rows):
			for column, (method, column_label) in enumerate(columns):
				# Panel, placed in inches from the top left
				panel_x = block_x + column * (1 + space) * panel
				panel_y = height - header - (row + 1) * panel - row * space * panel
				axis = figure.add_axes(
					[panel_x / width, panel_y / height, panel / width, panel / height]
				)

				# Data and model points of the panel
				reference = data[subsample]
				points = samples[method][f"{kind}_{steps}"][subsample]

				# Round-trip points that land far from their data point
				if kind == "reconstructed":
					far = np.linalg.norm(points - reference, axis=1) > far_distance
				else:
					far = np.zeros(len(points), dtype=bool)

				# Data in grey
				axis.scatter(
					reference[:, 0], reference[:, 1], s=grey_size,
					color="#d1d5db", linewidths=0, rasterized=True,
				)

				# Model points in the row color
				axis.scatter(
					points[~far, 0], points[~far, 1], s=point_size, color=color,
					alpha=0.9, linewidths=0, rasterized=True,
				)

				# Far points in black
				axis.scatter(
					points[far, 0], points[far, 1], s=far_size, color="#111827",
					alpha=0.9, linewidths=0, rasterized=True,
				)

				# Limits, without ticks
				axis.set_xlim(low[0], high[0])
				axis.set_ylim(low[1], high[1])
				axis.set_xticks([])
				axis.set_yticks([])

				# Objective name above the top row
				if row == 0:
					axis.set_title(column_label, pad=2, fontsize=6)

				# Row label left of the first block
				if block == 0 and column == 0:
					axis.text(
						-0.08, 0.5, row_label, transform=axis.transAxes,
						ha="right", va="center", fontsize=7,
					)

		# Rule above the block
		rule_y = (height - header + 0.17) / height
		figure.add_artist(Line2D(
			[(block_x + 0.02) / width, (block_x + block_width - 0.02) / width],
			[rule_y, rule_y], transform=figure.transFigure, color="#9ca3af",
			linewidth=0.5,
		))

		# Title of the block above the rule
		figure.text(
			(block_x + block_width / 2) / width, rule_y + 0.025 / height,
			title, ha="center", va="bottom", fontsize=7.5,
		)

	# Save
	figure.savefig(path, bbox_inches="tight", pad_inches=0.02, dpi=1200)
	print ("saved", path)


# Main Execution
if __name__ == "__main__":
	# Figure folder
	figure_dir = sys.argv[1]
	os.makedirs(figure_dir, exist_ok=True)

	# Toy runs
	runs_dir = "toy/runs"

	# Unconditional spiral and class-conditional two moons, one block each
	blocks = [
		("uncond", "spiral", "Unconditional"),
		("cond", "two_moons", "Class-conditional"),
	]

	# Objectives, one column each
	columns = [
		("mf", "MeanFlow"), ("bifm", "BiFM"), ("scbifm", "SC-BiFM"),
		("jscbifm", "JSC-BiFM"), ("jbifm", "JBiFM"), ("fjbifm", "FJBiFM"),
	]

	# Generation at 1 and 8 steps, and the round trip at 2 steps
	rows = [
		("generated", "1", "Generation\n1 step", "#1c6da6"),
		("generated", "8", "Generation\n8 steps", "#1c6da6"),
		("reconstructed", "2", "Inversion and\nReconstruction\n2 steps", "tab:orange"),
	]

	# Paper style
	plt.rcParams.update({
		"font.family": "STIXGeneral", "mathtext.fontset": "stix", "font.size": 8,
		"axes.titlesize": 7.5, "axes.labelsize": 8, "axes.linewidth": 0.6,
		"axes.edgecolor": "#9ca3af", "pdf.fonttype": 42,
	})

	# Figure
	path = f"{figure_dir}/toy_spiral_moons.png"
	draw_blocks(blocks, columns, rows, runs_dir, path)
