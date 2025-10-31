import torch
import os
import numpy as np
import json
import copy
from scipy.stats import entropy

from model import ViT, CNN, MLP, MultiLP, Conv, GonzaloMLP
from model_SIGMOID import MLP_Norm

parent_path = os.getcwd()
default_save_dir = os.path.join(parent_path, "results")


def one_hot(target):
    """
    Converts a vector with all possible indexes/classes in one-hot encoded matrix
    (len(ids), num_classes)
    """
    num_classes = 10
    # print(target)
    return np.squeeze(np.eye(num_classes)[target])


def load_model(model_name, criterion=True, wfile="best_model", save_dir=default_save_dir):
    model_dir = os.path.join(save_dir, model_name)

    with open(os.path.join(model_dir, "args.json"), "r") as fa:
        params = json.load(fa)
        print(params)
    fa.close()

    if not criterion:
        params["model_params"]["criterion"] = False

    if "vit" in model_name:
        model = ViT(**params["model_params"])
    elif "Gonzalo" in model_name:
        model = GonzaloMLP(**params["model_params"])    
    elif "Norm" in model_name:
        model = MLP_Norm(**params["model_params"])
    elif "mlp" in model_name:
        model = MLP(**params["model_params"])
    elif "cnn" in model_name:
        model = CNN(**params["model_params"])
    elif "conv" in model_name:
        model = Conv()
    elif "multi" in model_name:
        model = MultiLP(**params["model_params"])
    else:
        KeyError("Invalid agent name!")

    # get trained weights
    weights_path = os.path.join(model_dir, "weights/{}".format(f"{wfile}.pth"))
    state_dict = torch.load(weights_path)
    if 'batch' in state_dict.keys():
        print(
            "Loading pre-trained model weights for agent {}, epoch {}, batch {}".format(
                model_name, state_dict["epoch"], state_dict["batch"]
            )
        )
    else:
        print(
            "Loading pre-trained model weights for agent {}, epoch {}".format(
                model_name, state_dict["epoch"]
            )
        )
    # load them to the model
    #print_parameters(model)
    model_trained = copy.deepcopy(model)
    model_trained.load_state_dict(state_dict["model_state_dict"])
    del model, params
    return model_trained



def l1_penalty(params):
    """Returns the L1 penalty of the params."""
    l1_norm = sum(p.abs().sum() for p in params) #norm_1
    return l1_norm


