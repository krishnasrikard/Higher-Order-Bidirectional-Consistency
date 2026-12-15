# Importing Libraries
import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))
import argparse
import pprint, logging
import yaml
import engines.train_scaffold as train_scaffold


# Process Main Function
def process_main(fname: str, save_logs: bool = False) -> None:
	# Logging
	print ("Loading Parameters from the config file:", fname)

	# Load Config
	params = None
	with open(fname, 'r') as y_file:
		params = yaml.load(y_file, Loader=yaml.FullLoader)

	# Read rank and world size from environment variables set by accelerate
	rank = int(os.environ.get("RANK", 0))
	world_size = int(os.environ.get("WORLD_SIZE", 1))

	# Log Rank and World Size
	if rank == 0:
		print("Running on {} GPUs".format(world_size))
		print("Rank: {}".format(rank))
		print("Config Parameters:")
		print(pprint.pformat(params))

	# Save logs to file
	if save_logs and rank == 0:
		checkpoints = params.get("checkpoints", {})
		output_dir = checkpoints.get("output_dir", "exps")
		logging_dir = checkpoints.get("logging_dir", "logs")
		experiment_name = params.get("experiment_name", "v1")
		logs_file = os.path.join(
			output_dir,
			logging_dir,
			"stdouts",
			f"train_{experiment_name}.log"
		)
		os.makedirs(os.path.dirname(logs_file), exist_ok=True)

		# Write Standard Output to log file
		print ("Writing standard output and error to:", logs_file)
		sys.stdout = open(logs_file, 'a', buffering=1)
		sys.stderr = sys.stdout
		print ("Standard output and error are being logged to:", logs_file)

	# Launch the app with loaded config
	train_scaffold.main(params["method_name"], params["dataset_name"], args=params)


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
