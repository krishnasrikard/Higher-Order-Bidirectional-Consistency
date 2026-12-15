# Importing Libraries
import os, sys
import importlib
import logging

# Setting up Logger
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

# Main
def main(
	train_name,
	dataset_name,
	args
):
	logger.info(f'Training Name: {train_name}')

	return importlib.import_module(
		f'engines.{train_name}.{dataset_name}_train').main(
		args=args
	)