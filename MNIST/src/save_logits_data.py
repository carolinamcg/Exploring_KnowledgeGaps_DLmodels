import os
import torch
import json
import pandas as pd

from model import ViT, MLP, CNN, Conv, MultiLP, GonzaloMLP
from train_eval import Training


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
sigmoid_folder = True
save_dir = (
    os.path.join(parent_path, "SIGMOID_TRAINING/results")
    if sigmoid_folder
    else os.path.join(parent_path, "results")
)
# models_names = [
#     "Gonzalo_MLP",
#     "Gonzalo_MLP_SIGMOID",
#     "Gonzalo_MLP_SIGMOID_BCE",
#     "Gonzalo_MLP4",
#     "Gonzalo_MLP4_SIGMOID",
#     "Gonzalo_MLP4_SIGMOID_BCE",
# ]
models_names = [
    "Gonzalo_MLP4_SIGMOID",
    "Gonzalo_MLP4_SIGMOID_BCE",
]  # ["vit", "mlp", "cnn", "vit_2", "mlp_2", "conv", "vit_3", "multiLP"]
weights_loaded = "best_model"
weights_name = "" if weights_loaded == "best_model" else weights_loaded + "_"
IMG_SIZE = 28
batch_size = 1
ignore_classes = [1, 9]
num_classes = 10
data_file = "data/MNIST/excluded_1_9/train_dataset_normalized.pt"
data_name = ""
# data_file = "data/CIFAR10/mycifar10_10000.pt"
# data_name = "cifar10_10000"
gap = False

mode = "vecreps"  # "logits": saves a dataset with the final model's output logits;
# "vecreps": saves a dataset with the model's vector representation of each input sample (the one that multiplies w/ classifier layer)
save_data_dir = os.path.join(parent_path, f"data/{mode}_dataset")
os.makedirs(save_data_dir, exist_ok=True)


if __name__ == "__main__":

    dataset = torch.load(
        os.path.join(
            parent_path,
            data_file,
        )
    )

    loader = torch.utils.data.DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,  # VERY IMPORTANT THAT SHUFFLE IS FALSE
    )

    for model_name in models_names:
        print(
            f"*************** MODEL TO BE EVALUATED: {model_name} ***********************"
        )
        # model_params["weight_init"] = w_init
        model_dir = os.path.join(save_dir, model_name)
        args_dir = os.path.join(model_dir, "args.json")  # args

        with open(os.path.join(model_dir, "args.json"), "r") as fa:
            params = json.load(fa)
            # params["model_params"]["criterion"] = False
            print(params)
        fa.close()

        if "vit" in model_name:
            model = ViT(**params["model_params"])
        elif "Gonzalo" in model_name:
            model = GonzaloMLP(**params["model_params"])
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

        for k, v in params.items():
            print(f"{k}: {str(v)}")

        train_eval = Training(
            model,
            model_name=model_name,
            optimizer=None,
            base_path=save_dir,
        )
        print(train_eval.print_parameters())

        # Weights to load: best ones
        weights_path = os.path.join(model_dir, "weights/{}.pth".format(weights_loaded))
        if mode == "logits":
            logits, targets = train_eval.get_logits(
                loader,
                load_weights_path=weights_path,
                ignore_classes=ignore_classes,
                num_classes=num_classes,
                gap=gap,
            )
        elif mode == "vecreps":
            logits, targets, classifw = train_eval.get_xrep(
                loader,
                load_weights_path=weights_path,
                ignore_classes=ignore_classes,
                num_classes=num_classes,
                gap=gap,
                get_classw=True,
            )
            if classifw is not None:
                torch.save(
                    classifw,
                    os.path.join(
                        save_data_dir,
                        f"{model_name}_{weights_name}_classifierweights.pt",
                    ),
                )
        else:
            print("WRONG MODE")

        torch.save(
            logits,
            os.path.join(
                save_data_dir, f"{model_name}_{weights_name}_{data_name}_X{mode}data.pt"
            ),
        )
        torch.save(
            targets,
            os.path.join(
                save_data_dir, f"{model_name}_{weights_name}_{data_name}_Y{mode}data.pt"
            ),
        )

        del targets, logits
