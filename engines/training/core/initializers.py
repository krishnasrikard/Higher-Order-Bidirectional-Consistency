# Importing Libraries
import numpy as np
import math

import torch
import torchvision
import torchvision.transforms as T

import os, sys
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "../..")))
import copy
from utils.criteria.mf_loss import MeanFlow_Loss
from utils.criteria.bifm_loss import BiFM_Loss
from utils.criteria.scbifm_loss import SCBiFM_Loss
from utils.criteria.jbifm_loss import JBiFM_Loss
from utils.criteria.fjbifm_loss import FJBiFM_Loss
from utils.criteria.jscbifm_loss import JSCBiFM_Loss
from utils.criteria.sd3_meanflow_loss import SD3MeanFlow_Loss
from utils.criteria.sd3_bifm_loss import SD3BiFM_Loss
from utils.criteria.sd3_jbifm_loss import SD3JBiFM_Loss


# Create Loss Function
def create_loss_fn(loss_function_name: str, loss_arguments: dict):
	# Pop `loss_function_name` from loss arguments
	loss_arguments = copy.deepcopy(loss_arguments)
	_ = loss_arguments.pop("loss_function_name", None)

	# Return loss function
	if loss_function_name == "MeanFlow_Loss":
		return MeanFlow_Loss(**loss_arguments)
	elif loss_function_name == "BiFM_Loss":
		return BiFM_Loss(**loss_arguments)
	elif loss_function_name == "SCBiFM_Loss":
		return SCBiFM_Loss(**loss_arguments)
	elif loss_function_name == "JBiFM_Loss":
		return JBiFM_Loss(**loss_arguments)
	elif loss_function_name == "FJBiFM_Loss":
		return FJBiFM_Loss(**loss_arguments)
	elif loss_function_name == "JSCBiFM_Loss":
		return JSCBiFM_Loss(**loss_arguments)
	elif loss_function_name == "SD3MeanFlow_Loss":
		return SD3MeanFlow_Loss(**loss_arguments)
	elif loss_function_name == "SD3BiFM_Loss":
		return SD3BiFM_Loss(**loss_arguments)
	elif loss_function_name == "SD3JBiFM_Loss":
		return SD3JBiFM_Loss(**loss_arguments)
	else:
		raise ValueError(f"Unsupported loss function: {loss_function_name}")
