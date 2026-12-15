# Importing Libraries
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pprint, logging
import yaml
from utils.distributed import init_distributed
from utils.logging import get_logger
import engines.inversion_test_scaffold as inversion_test_scaffold


# Process Main Function
def process_main(fname, save_logs=False):
	# Logging
	logger = get_logger(force=True)
	logger.setLevel(logging.INFO)
	logger.info(f"Loading Parameters from: {fname}")

	# Load Config
	params = None
	with open(fname, 'r') as y_file:
		params = yaml.load(y_file, Loader=yaml.FullLoader)

	# Init distributed (access to comm between GPUS on same machine)
	init_distributed(params)
	rank = params["rank"]
	world_size = params["world_size"]

	# Log Rank and World Size
	if rank == 0:
		logger.info(f"Running on {world_size} GPUs")
		logger.info(f"Rank: {rank}")
		logger.info("Config Parameters:")
		logger.info(pprint.pformat(params))

	# Launch the app with loaded config
	inversion_test_scaffold.main(params["method_name"], params["dataset_name"], args=params)


# Main Function
if __name__ == '__main__':
	# Argument Parser
	parser = argparse.ArgumentParser()
	parser.add_argument(
		'--fname',
		type=str,
		help='Name of config file to load',
		default='configs.yaml'
	)
	parser.add_argument(
		'--save_logs',
		action='store_true',
		help='If True, save logs to file',
		default=False
	)

	# Parse Arguments
	args = parser.parse_args()

	# Start Processes
	process_main(
		fname=args.fname,
		save_logs=args.save_logs
	)
