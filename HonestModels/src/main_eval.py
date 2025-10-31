import logging
import os
import torch
import json
import pandas as pd

from model import HumbleModel, CockyModel
from encoders import *
from ResNet18 import ResNet18_encoder
from train_eval import Training
from load_datasets import load_torchdataset_test

#TODO:
# eval on the training dataset as well?

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
save_dir = os.path.join(parent_path, "results")
models_names = [
    "CockyModel_cnn_smaller",
    "HumbleModel_cnn_smaller",
    "CockyModel_resnet",
    "HumbleModel_resnet",
    "AlignedModel_resnet"
]
encoder_names = ["cnn", "cnn", "resnet18", "resnet18", "resnet18"]

weights_loaded = "best_model"
weights_name = "" if weights_loaded == "best_model" else weights_loaded + "_"
LOG_FILENAME = r"testeval_{}{}.log".format(weights_name, models_names)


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
        train_dataset_path = params["train_dataset"]
        logger.info(f" -> Loading {train_dataset_path} test dataset")
        if os.path.exists(train_dataset_path):
            # load dataset from local folder
            dataset = torch.load(train_dataset_path)
        else:
            # load from torchvision
            test_dataset = load_torchdataset_test(
                train_dataset_path,
                DOWNLOAD_PATH=os.path.join(parent_path, "data"),
                asgap=False,
            )

        test_loader = torch.utils.data.DataLoader(
            test_dataset,
            batch_size=64,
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
        else:
            raise InvalidModelError("Invalid encoder name")

        if "Humble" in model_name:
            model = HumbleModel(encoder=encoder, **params["model_params"])
        elif "Cocky" in model_name:
            model = CockyModel(encoder=encoder, **params["model_params"])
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
        targets, preds, preds_prob, all_probs = train_eval.test(
            test_loader,
            load_weights_path=weights_path,
            save_all_probs=False,
        )

        results = {"GT": targets, "Preds": preds, "Pred probs": preds_prob}
        df = pd.DataFrame(results)
        df.to_csv(
            os.path.join(model_dir, f"testeval_{weights_name}results.xlsx"),
            index=False,
        )

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()
