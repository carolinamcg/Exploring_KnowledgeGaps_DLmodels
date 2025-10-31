import logging
import os
import torch
import json
import pandas as pd

from model import HumbleModel, CockyModel, AlignedModel, HybridModel
from encoders import *
from ResNet18 import ResNet18_encoder
from VGG16 import get_vgg
from train_eval import Training
from load_datasets import load_torchdataset_train, load_torchdataset_test

# TODO:
#Check for 0 grads!!!

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
save_dir = os.path.join(parent_path, "results")
models_names = [
    # "CockyModel_cnn_smaller",
    # "HumbleModel_cnn_smaller",
    # "CockyModel_resnet",
    # "HumbleModel_resnet",
    # "AlignedModel_resnet",
    # "HumbleModel_resnet_nopenal"
    # "HybridModel_cnn_smaller2",
    # "HybridModel_resnet2",
    #"HumbleModel_vgg_cifar",
    #"HumbleModel_resnet_cifar_xavierinit", # 27/08/2025 --> small norm weights
    "HumbleModel_resnet_cifar_xavierinit" # 27/08/2025 --> rich learning?


]
encoder_names = [
    # "cnn", 
    # "cnn", 
    # "resnet18", 
    # "resnet18", 
    # "resnet18",
     "resnet18",
    # "vgg16",
    ]

weights_loaded = "best_model"
weights_name = "" if weights_loaded == "best_model" else weights_loaded + "_"

batch_size = 1
eval_on = "test"  # "test"
asgap = True
LOG_FILENAME = r"{}{}inference_{}{}.log".format(
    eval_on, "gap" if asgap else "", weights_name, models_names
)


if __name__ == "__main__":
    # config log
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file

    for model_name, encoder_name in zip(models_names, encoder_names):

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
        fh = logging.FileHandler(os.path.join(save_dir, LOG_FILENAME))
        fh.setLevel(logging.DEBUG)
        fh.setFormatter(formatter)
        logger.addHandler(fh)

        print(
            f"*************** MODEL INITIALIZED WITH {model_name}-{encoder_name} ***********************"
        )

        model_dir = os.path.join(save_dir, model_name)
        args_dir = os.path.join(model_dir, "args.json")  # args

        with open(os.path.join(model_dir, "args.json"), "r") as fa:
            params = json.load(fa)
            print(params)
        fa.close()

        # GET TEST SET
        eval_dataset_path = params["train_dataset"]
        if asgap and "cifar" in eval_dataset_path:
            eval_dataset_path = "MNIST"
        elif asgap and "MNIST" in eval_dataset_path:
            eval_dataset_path = "cifar10"
        if eval_on == "train":
            logger.info(
                f" -> Loading {eval_dataset_path} train dataset with 'as gap'={asgap}"
            )
            # load from torchvision
            gap_dataset = load_torchdataset_train(
                eval_dataset_path,
                DOWNLOAD_PATH=os.path.join(parent_path, "data"),
                asgap=asgap,
            )
        elif eval_on == "test":
            logger.info(
                f" -> Loading {eval_dataset_path} test dataset with 'as gap'={asgap}"
            )
            # load from torchvision
            gap_dataset = load_torchdataset_test(
                eval_dataset_path,
                DOWNLOAD_PATH=os.path.join(parent_path, "data"),
                asgap=asgap,
            )
        else:
            KeyError("Inavlid 'eval_on': either eval on train or on test")

        test_loader = torch.utils.data.DataLoader(
            gap_dataset,
            batch_size=batch_size,
            shuffle=False,  # VERY IMPORTANT THAT SHUFFLE IS FALSE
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

        logger.info(
            f" ------------------ Model type: {model_name}-{encoder_name} -----------------------------"
        )
        logger.info("Model parameters: ")
        for k, v in params.items():
            logger.info(f"{k}: {str(v)}")

        if not torch.cuda.is_available():
            KeyError("CUDA NOT AVAILABLE")

        model.to(device)
        train_eval = Training(
            model,
            model_name=model_name,
            optimizer=None,
            base_path=save_dir,
        )
        logger.info(train_eval.print_parameters())

        weights_path = os.path.join(model_dir, "weights/{}.pth".format(weights_loaded))
        (
            preds,
            probs_singlepred,
            probs_multipred,
            ixs_Nopreds,
            ixs_multipred,
            ixs_normal,
            ginis,
        ) = train_eval.inference_stats(
            test_loader,
            load_weights_path=weights_path,
            batch_size=batch_size,
        )

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()
