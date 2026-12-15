# Importing Libraries
import os, sys
import importlib
import logging

# Setting up Logger
logging.basicConfig(stream=sys.stdout, level=logging.INFO)
logger = logging.getLogger()

# Main
def main(
	test_name,
	dataset_name,
	args
):
	logger.info(f'Testing Name: {test_name}')

	return importlib.import_module(
		f'engines.{test_name}.{dataset_name}_evaluate_inversion').main(
		args=args
	)