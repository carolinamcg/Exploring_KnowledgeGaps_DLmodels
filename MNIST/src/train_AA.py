import logging
import os
import torch
import json
from sklearn.model_selection import train_test_split

from AA_model import AdvAttack
from train_eval import Training


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
save_dir = os.path.join(parent_path, "results")
exclude_folder = "excluded_1_9"

val_size = 0.2
epochs = 100
models_names = ["mlp"]
LOG_FILENAME = r"training.log"
checkpoint_metric = "val_Loss"
IMG_SIZE = 28

params = {
    "lr": 0.1,
    "batch_size": 32,
    "scheduler": True,
    "scheduler_step_size": 30,
    "scheduler_gamma": 0.7,
    "model_params": { 
        "input_size": (1, IMG_SIZE, IMG_SIZE),
        "l1_weight": 0.01,
    }
}


if __name__ == "__main__":
    # config log
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file

    #load dataset
    dataset = torch.load(os.path.join(parent_path, "data/MNIST/{}/train_dataset_normalized.pt".format(exclude_folder)))

    for pre_model in models_names:
        # each model will have a different dataset split -> differetn training dataset
        train_dataset, val_dataset = train_test_split(
            dataset, test_size=val_size, random_state=42 #CHANGE: Allowed the seed here for now
            )

        print(
            f"*************** MODEL 4 AA INITIALIZED WITH {pre_model} ***********************"
        )
        model_name = f"AA_{pre_model}"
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

        params['model_params']['model_name'] = pre_model
        model = AdvAttack(**params['model_params'])
        optimizer = torch.optim.SGD(model.parameters(), lr=params["lr"]) #CNN

        train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=params["batch_size"], shuffle=True)
        val_loader = torch.utils.data.DataLoader(val_dataset, batch_size=params["batch_size"], shuffle=True)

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
            #d_model=model_params["d_model"],
            #factor=4,
            #warmup_rate=0.2,
        )

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()