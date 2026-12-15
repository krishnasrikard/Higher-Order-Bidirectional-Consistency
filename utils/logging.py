# Importing Libraries
import torch
import os, sys, warnings
import logging


def gpu_timer(closure, log_timings=True):
	"""
	Helper function to measure GPU execution time for a given closure (function).
	
	Args:
		closure (callable): A function whose GPU execution time is to be measured.
		log_timings (bool): Whether to log timings. Defaults to True if CUDA is available.

	Returns:
		result: The result of the closure function.
		elapsed_time (float): The time taken (in milliseconds) to execute the closure on the GPU.
	"""
	log_timings = log_timings and torch.cuda.is_available()

	elapsed_time = -1.  # Default value if timings are not logged
	if log_timings:
		# Create CUDA events to measure time
		start = torch.cuda.Event(enable_timing=True)
		end = torch.cuda.Event(enable_timing=True)
		start.record()

	result = closure()  # Execute the closure function

	if log_timings:
		end.record()
		torch.cuda.synchronize()  # Wait for all GPU operations to finish
		elapsed_time = start.elapsed_time(end)  # Measure elapsed time in milliseconds

	return result, elapsed_time


# Logging format and date format for consistent log messages
LOG_FORMAT = "[%(levelname)-8s][%(asctime)s][%(funcName)-25s] %(message)s"
DATE_FORMAT = "%Y-%m-%d %H:%M:%S"


def get_logger(name=None, force=False):
	"""
	Creates and returns a logger with a predefined format.

	Args:
		name (str): Name of the logger. Defaults to None.
		force (bool): Whether to force reconfiguration of the logger. Defaults to False.

	Returns:
		logging.Logger: Configured logger instance.
	"""
	logging.basicConfig(
		stream=sys.stdout, level=logging.INFO,
		format=LOG_FORMAT, datefmt=DATE_FORMAT, force=force
	)
	return logging.getLogger(name=name)


class CSVLogger(object):
	"""
	A simple logger to write data to a CSV file.

	Args:
		fname (str): File name of the CSV file.
		*argv: Variable arguments for column headers and their formats.
	"""
	def __init__(self, fname, *argv, write_headers=True):
		# File name for the CSV log
		self.fname = fname

		# Data types for each column
		self.types = []

		# Store Types
		for i, v in enumerate(argv):
			self.types.append(v[0])  # Store the format specifier

		# Write headers to the CSV file
		if write_headers:
			with open(self.fname, '+a') as f:
				for i, v in enumerate(argv, 1):
					if i < len(argv):
						print(v[1], end=',', file=f)  # Write header with a comma
					else:
						print(v[1], end='\n', file=f)  # Write the last header with a newline

	def log(self, *argv):
		"""
		Logs a row of data to the CSV file.

		Args:
			*argv: Variable arguments for the data to be logged.
		"""
		with open(self.fname, '+a') as f:
			for i, tv in enumerate(zip(self.types, argv), 1):
				end = ',' if i < len(argv) else '\n'  # Add a comma or newline
				print(tv[0] % tv[1], end=end, file=f)  # Format and write the data


class AverageMeter(object):
	"""
	Computes and stores the average, current value, and other statistics.
	Useful for tracking metrics during training or evaluation.
	"""

	def __init__(self):
		self.reset()

	def reset(self):
		"""Resets all statistics to their initial state."""
		self.val = 0
		self.avg = 0
		self.max = float('-inf')
		self.min = float('inf')
		self.sum = 0
		self.count = 0

	def update(self, val, n=1):
		"""
		Updates the statistics with a new value.

		Args:
			val (float): The new value to update.
			n (int): The weight of the new value (e.g., batch size). Defaults to 1.
		"""
		self.val = val
		try:
			self.max = max(val, self.max)  # Update maximum value
			self.min = min(val, self.min)  # Update minimum value
		except Exception:
			pass  # Handle cases where val is not comparable
		self.sum += val * n  # Update the sum
		self.count += n  # Update the count
		self.avg = self.sum / self.count  # Compute the new average


def grad_logger(named_params):
	"""
	Logs gradient statistics for named parameters in a model.

	Args:
		named_params (iterable): Iterable of (name, parameter) tuples.

	Returns:
		AverageMeter: Statistics of gradient norms, including first and last layer gradients.
	"""
	stats = AverageMeter()
	stats.first_layer = None
	stats.last_layer = None
	for n, p in named_params:
		if (p.grad is not None) and not (n.endswith('.bias') or len(p.shape) == 1):
			grad_norm = float(torch.norm(p.grad.data))  # Compute gradient norm
			stats.update(grad_norm)
			if 'qkv' in n:  # Check if the parameter belongs to a specific layer
				stats.last_layer = grad_norm
				if stats.first_layer is None:
					stats.first_layer = grad_norm
	if stats.first_layer is None or stats.last_layer is None:
		stats.first_layer = stats.last_layer = 0.  # Default to 0 if no gradients are found
	return stats


def adamw_logger(optimizer):
	"""
	Logs the magnitude of first and second momentum buffers in AdamW optimizer.

	Args:
		optimizer (torch.optim.Optimizer): The AdamW optimizer instance.

	Returns:
		dict: Statistics of the first ('exp_avg') and second ('exp_avg_sq') momentum buffers.
	"""
	# Assertions
	assert isinstance(optimizer, torch.optim.AdamW), "Optimizer must be an instance of torch.optim.AdamW"

	state = optimizer.state_dict().get('state')  # Get optimizer state
	exp_avg_stats = AverageMeter()
	exp_avg_sq_stats = AverageMeter()
	for key in state:
		s = state.get(key)
		exp_avg_stats.update(float(s.get('exp_avg').abs().mean()))  # Log first momentum
		exp_avg_sq_stats.update(float(s.get('exp_avg_sq').abs().mean()))  # Log second momentum
	return {'exp_avg': exp_avg_stats, 'exp_avg_sq': exp_avg_sq_stats}