import logging
import os
import torch
import json
from sklearn.model_selection import train_test_split

from models_params import get_params
from model import HumbleModel, CockyModel, AlignedModel, HybridModel
from encoders import *
from ResNet18 import ResNet18_encoder  # another encoder to train well on cifar100
from VGG16 import get_vgg
from train_eval import Training
from load_datasets import load_torchdataset_train

## TODO:
# allow to choose other optimizers
# allow to train sequential different models on different datasets

# train ["CockyModel_cnn_smaller", "HumbleModel_cnn_smaller"]
# train HumbleModel_resnet with large_logits_penal==0 and chek inference stats again
# train with scalarproj as well?

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
save_dir = os.path.join(parent_path, "results")
models_names = [
    # "CockyModel_cnn_smaller",
    # "HumbleModel_cnn_smaller",
    #"CockyModel_resnet",
    #"HumbleModel_resnet",
    #"AlignedModel_resnet",
    #"HumbleModel_resnet_nopenal"
    # "HybridModel_cnn_smaller2",
    # "HybridModel_resnet2",
    #"HumbleModel_vgg_cifar",
    #"HumbleModel_vgg_cifar_richinit", # 27/08/2025 --> low initial weight norms
    "HumbleModel_resnet_cifar_xavierinit" # 27/08/2025 --> rich learning? richinit

]
encoder_names = [
                # "cnn", 
                #"cnn", 
                #"resnet18", 
                #"resnet18", 
                "resnet18",
                # "vgg16",
                ]  # resnet18

large_logits_penal = 0  # penalization in loss for HumbleModel
LOG_FILENAME = r"training.log"
checkpoint_metric = "val_Loss"
val_size = 0.2

train_dataset_path = "cifar10" #"cifar10" "MNIST"



if __name__ == "__main__":
    # config log
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file

    if os.path.exists(train_dataset_path):
        # load dataset from local folder
        dataset = torch.load(train_dataset_path)
    else:
        # load from torchvision
        dataset = load_torchdataset_train(
            train_dataset_path,
            DOWNLOAD_PATH=os.path.join(parent_path, "data"),
            asgap=False,
        )

    train_dataset, val_dataset = train_test_split(
        dataset, test_size=val_size, random_state=42
    )

    for model_name, encoder_name in zip(models_names, encoder_names):
        print(
            f"*************** MODEL INITIALIZED WITH {model_name} ***********************"
        )

        custom_act = (5, 1) if "Humble" in model_name else (4, 1)

        params = get_params(
            model_name,
            encoder_name,
            train_dataset_path,
            large_logits_penal,
            custom_act_a=custom_act[0],
            custom_act_b=custom_act[1],
            val_size=val_size,
        )
        if encoder_name == "cnn":
            encoder = CNN_encoder(**params["encoder_params"])
        elif encoder_name == "mlp":
            encoder = MLP_encoder(**params["encoder_params"])
        elif encoder_name == "vit":
            encoder = ViT_encoder(**params["encoder_params"])
        elif encoder_name == "resnet18":
            encoder = ResNet18_encoder(**params["encoder_params"])
        elif encoder_name == "vgg16":
            encoder = get_vgg(**params["encoder_params"])
        else:
            raise InvalidModelError("Invalid encoder name")

        if "Humble" in model_name:
            model = HumbleModel(encoder=encoder, **params["model_params"])
        elif "Aligned" in model_name:
            model = AlignedModel(encoder=encoder, **params["model_params"])
        elif "Cocky" in model_name:
            model = CockyModel(encoder=encoder, **params["model_params"])
        elif "Hybrid" in model_name:
            model = HybridModel(encoder=encoder, **params["model_params"])
        else:
            KeyError("Invalid agent name!")

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=params["lr"],
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=0.000,
        )

        # CREATE FOLDERS only when everything has worked
        model_dir = os.path.join(save_dir, model_name)
        os.makedirs(model_dir, exist_ok=True)
        args_dir = os.path.join(model_dir, "args.json")  # args

        # config logger
        logger = logging.getLogger("")
        logger.setLevel(logging.DEBUG)
        logger.propagate = 0

        # Format for our loglines
        formatter = logging.Formatter(
            "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
        )
        # Setup console logging
        ch = logging.StreamHandler()
        ch.setLevel(logging.DEBUG)
        ch.setFormatter(formatter)
        logger.addHandler(ch)
        # Setup file logging as well
        # create file handler which logs even debug messages
        fh = logging.FileHandler(os.path.join(model_dir, LOG_FILENAME))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=params["batch_size"], shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=params["batch_size"], shuffle=True
        )

        if not torch.cuda.is_available():
            KeyError("CUDA NOT AVAILABLE")
        
        logger.info(f"----> DEVICE: {device}")

        logger.info(f" ---- > Model type: {model_name}")
        logger.info("Model parameters: ")
        for k, v in params.items():
            logger.info(f"{k}: {str(v)}")

        # Save the dictionary to a JSON file
        params["train_dataset"] = (
            train_dataset_path  # save dataset that the model was trained on as well
        )
        with open(args_dir, "w") as f:
            json.dump(params, f, indent=4)  # 'indent=4' for pretty printing

        logger.info("Epochs: {}".format(params["epochs"]))
        logger.info(f"Optimizer: {optimizer}")
        logger.info(f"Checkpoint_metric: {checkpoint_metric}")



        model.to(device)
        train_eval = Training(
            model,
            model_name=model_name,
            optimizer=optimizer,
            epoch_freq=params["epoch_freq"],
            patience=params["patience"],
            min_delta=params["min_delta"],
            scheduler=params["scheduler"],
            step_size=params["scheduler_step_size"],
            gamma=params["scheduler_gamma"],
            base_path=save_dir,
        )
        logger.info(train_eval.print_parameters())

        train_eval.train(
            params["epochs"],
            train_loader,
            val_loader,
            checkpoint_metric=checkpoint_metric,
            # d_model=model_params["d_model"],
            # factor=4,
            # warmup_rate=0.2,
        )

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        del model, encoder, params
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()
