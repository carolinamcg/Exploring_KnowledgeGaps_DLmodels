import logging
import os
import torch
import json
from sklearn.model_selection import train_test_split

from model import ViT, MLP, CNN, Conv, MultiLP, GonzaloMLP
from train_eval import Training


### ATTENTION:
## Due to my stupidity and an outdated OS, some of these models were run in 'cpu'...
## So, the training times are not to be trusted at least

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
sigmoid_folder = False
save_dir = (
    os.path.join(parent_path, "SIGMOID_TRAINING/results")
    if sigmoid_folder
    else os.path.join(parent_path, "results")
)
exclude_folder = "excluded_1_9"

val_size = 0.2
epochs = 200
models_names = ["vit_small"]  # ["vit_2", "mlp_2", "cnn_2", "conv"] #Gonzalo_MLP_ADAM
LOG_FILENAME = r"training.log"
checkpoint_metric = "val_Loss"
zoom_in=False
IMG_SIZE = 28


vit_params = {
    "lr": 0.003,
    "batch_size": 64,
    "scheduler": False,
    "scheduler_step_size": None,
    "scheduler_gamma": None,
    "model_params": {
        "num_layers": 1,
        "d_model": 64,
        "num_heads": 8,
        "conv_hidden_dim": 128,
        "patch_size": 7,
        "in_channels": 1,
        "att_dropout_rate": 0.1,
        "dropout_rate": 0.1,
        "max_seq_len": 16,  # num_patches
        "no_embed_classtoken": True,
        "standard1Dpe": False,
        "add_pos_emb": True,
        "class_token": True,
        "n_classes": 10,
        "weight_init": "jax_nlhb",
    },
}

mlp_params = {
    "lr": 0.001,
    "batch_size": 64,
    "scheduler": False,
    "scheduler_step_size": None,
    "scheduler_gamma": None,
    "weight_decay": 0,  # ADD L2 regularizer to weights
    "model_params": {
        "mlp_hidden": 28 * 28,
        "mlp_in": 28 * 28,
        "n_classes": 10,
        "weight_init": "",
        "no_softmax": False, #CHANGED
    },
}

gonzalomlp_params = {
    "lr": 0.0001,
    "alpha": 0.99,
    "batch_size": 64,
    "scheduler": False,
    "scheduler_step_size": None,
    "scheduler_gamma": None,
    "weight_decay": 0,
    "model_params": {
        "mlp_in": 784,
        "n_classes": 10,
        "weight_init": "",
        "original": True,
        "no_softmax": False,
        "loss_func": "",
    },
}


def compute_cnn_fc1_in(conv1, conv2):
    out_side0 = (
        1 + (IMG_SIZE - 1 * (conv1[1] - 1) - 1) / conv1[2]
    )  # 1 + (in_size - 1 * (kernel_size - 1) -1)/stride
    out_side1 = 1 + (out_side0 - 1 * (conv2[1] - 1) - 1) / conv2[2]
    out_maxpool = out_side1 / 2
    return int(
        (out_maxpool**2) * conv2[0]
    )  # this is squared because the image is sequared and so the kernel


cnn_params = {
    "lr": 0.001,
    "batch_size": 128,
    "scheduler": True,
    "scheduler_step_size": 30,  # 1,
    "scheduler_gamma": 0.7,  # 0.7,
    "model_params": {
        "conv1": (32, 3, 1),  # out_channels, kernel_size, stride
        "conv2": (64, 3, 1),
        "in_channels": 1,
        "fc1_in": compute_cnn_fc1_in((32, 3, 1), (64, 3, 1)),
        "fc1_out": 128,
        "n_classes": 10,
        "dropout": False,
        "silu": False,
        "big_cnn": True,
    },
}


conv_params = {
    "lr": 0.01,
    "batch_size": 64,
    "scheduler": False,
    "scheduler_step_size": None,  # 30,
    "scheduler_gamma": None,  # 0.7,
    "weight_decay": 0,
}


multilp_params = {
    "lr": 0.001,
    "batch_size": 64,
    "scheduler": True,
    "scheduler_step_size": 30,
    "scheduler_gamma": 0.7,
    "model_params": {
        "mlp_hidden": 28 * 28 * 2,
        "mlp_in": 28 * 28,
        "n_classes": 10,
        "weight_init": "",
    },
}

if __name__ == "__main__":
    # config log
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file

    # load dataset
    dataset = torch.load(
        os.path.join(
            parent_path,
            "data/MNIST/{}/train_dataset_normalized.pt".format(exclude_folder),
        )
    )

    for model_name in models_names:
        # each model will have a different dataset split -> differetn training dataset
        train_dataset, val_dataset = train_test_split(
            dataset,
            test_size=val_size, random_state=42
        )

        print(
            f"*************** MODEL INITIALIZED WITH {model_name} ***********************"
        )
        # model_params["weight_init"] = w_init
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

        if "vit" in model_name:
            assert (
                IMG_SIZE % vit_params["model_params"]["patch_size"] == 0
            ), "image dimensions must be divisible by the patch size"
            vit_params["model_params"]["max_seq_len"] = (
                IMG_SIZE // vit_params["model_params"]["patch_size"]
            ) ** 2

            params = vit_params
            model = ViT(**vit_params["model_params"])
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=vit_params["lr"],
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=0.000,
            )
        elif "Gonzalo" in model_name:
            params = gonzalomlp_params
            model = GonzaloMLP(**gonzalomlp_params["model_params"])
            optimizer = torch.optim.RMSprop(
                model.parameters(),
                lr=gonzalomlp_params["lr"],
                alpha=gonzalomlp_params["alpha"],
                weight_decay=gonzalomlp_params["weight_decay"],
            )
            # optimizer = torch.optim.Adam(
            #     model.parameters(),
            #     lr=gonzalomlp_params["lr"],
            #     betas=(0.9, 0.999),
            #     eps=1e-08,
            #     weight_decay=gonzalomlp_params["weight_decay"],
            # )
        elif "mlp" in model_name:
            params = mlp_params
            model = MLP(**mlp_params["model_params"])
            optimizer = torch.optim.SGD(
               model.parameters(),
               lr=mlp_params["lr"],
               weight_decay=mlp_params["weight_decay"],
            )
        elif "cnn" in model_name:
            params = cnn_params
            model = CNN(**cnn_params["model_params"])
            optimizer = torch.optim.Adadelta(
                model.parameters(), lr=cnn_params["lr"]
            )  # CNN
        elif "conv" in model_name:
            params = conv_params
            model = Conv()
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=conv_params["lr"],
                weight_decay=conv_params["weight_decay"],
            )  # CNN
        elif "multi" in model_name:
            params = multilp_params
            model = MultiLP(**multilp_params["model_params"])
            #optimizer = torch.optim.SGD(
            #    model.parameters(), lr=multilp_params["lr"]
            #)  # CNN
            optimizer = torch.optim.Adam(
                model.parameters(),
                lr=vit_params["lr"],
                betas=(0.9, 0.999),
                eps=1e-08,
                weight_decay=0.000,
            )
        else:
            KeyError("Invalid agent name!")

        train_loader = torch.utils.data.DataLoader(
            train_dataset, batch_size=params["batch_size"], shuffle=True
        )
        val_loader = torch.utils.data.DataLoader(
            val_dataset, batch_size=params["batch_size"], shuffle=True
        )

        logger.info(f" ---- > Model type: {model_name}")
        if val_size != 0.2:
            logger.info(f"Validation size different for the model: {val_size}")
        logger.info("Model parameters: ")
        for k, v in params.items():
            logger.info(f"{k}: {str(v)}")

        # Save the dictionary to a JSON file
        with open(args_dir, "w") as f:
            json.dump(params, f, indent=4)  # 'indent=4' for pretty printing

        logger.info(f"Epochs: {epochs}")
        logger.info(f"Optimizer: {optimizer}")
        logger.info(f"Checkpoint_metric: {checkpoint_metric}")

        model.to(device)
        train_eval = Training(
            model,
            model_name=model_name,
            optimizer=optimizer,
            scheduler=params["scheduler"],
            step_size=params["scheduler_step_size"],
            gamma=params["scheduler_gamma"],
            base_path=save_dir,
        )
        logger.info(train_eval.print_parameters())

        train_eval.train(
            epochs,
            train_loader,
            val_loader,
            checkpoint_metric=checkpoint_metric,
            zoom_in=zoom_in,
            # d_model=model_params["d_model"],
            # factor=4,
            # warmup_rate=0.2,
        )

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()
