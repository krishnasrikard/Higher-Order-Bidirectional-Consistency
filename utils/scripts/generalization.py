# Importing Libraries
import numpy as np
import os, sys, warnings
import copy

os.environ["CUDA_LAUNCH_BLOCKING"] = "1"
os.environ["TORCH_USE_CUDA_DSA"] = "1"
warnings.filterwarnings("ignore", category=UserWarning)


def deep_update(original_dict, update_dict):
    """
    Recursively updates the original dictionary with values from the update dictionary
    of arbitrary depth, ensuring we only update specific leaf nodes.
    """
    for key, val in update_dict.items():
        if key not in original_dict:
            raise KeyError(f"Key '{key}' not found in original config.")
        
        # If both are dictionaries, recurse deeper to avoid replacing the entire sub-dict
        if isinstance(val, dict) and isinstance(original_dict[key], dict):
            deep_update(original_dict[key], val)
        else:
            # Overwrite the value for lists, scalar values, or if the original key was `None`
            original_dict[key] = val


def update_config_for_generalization(config_params, json_params):
    """
    Generates a list of updated configurations for generalization tests.
    """
    params_list = []

    # Iterate over each experiment's settings in json_params
    for exp_name, settings_to_update in json_params.items():
        # Create an independent copy of the original config_params
        params = copy.deepcopy(config_params)

        # Apply the deep dictionary merge
        deep_update(params, settings_to_update)

        # Append updated config dictionary to return list
        params_list.append(params)

    return params_list