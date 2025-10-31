import logging
import os
import torch
import json
import pandas as pd

# from sklearn.model_selection import train_test_split

from GradsFourierModel import GapDetector
from train_eval import Training

# Better w/ normalized data
# Confirmer training imgs fourier plots!
# Do I need validation? I thought no, because it's just to have a max performance


def normalization(data):
    # len(data) = batch_size;
    _, labels = zip(*data)
    norm_ins = torch.zeros((len(data), data[0][0].shape[0], data[0][0].shape[1]))
    for ix in range(len(data)):
        norm_ins[ix] = (data[ix][0] - data[ix][0].min(-1, keepdim=True)[0]) / data[ix][
            0
        ].max(-1, keepdim=True)[0]
        # since these samples are fourier PSD, teh min will be ~0
    return norm_ins.float(), torch.tensor(labels)


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
save_dir = os.path.join(parent_path, "results")
agent_name = "mlp"
model_name = "FourierKGAPDectective"
normalize = False
#val_size = 0.2
epochs = 200
LOG_FILENAME = r"training.log"
checkpoint_metric = "train_Loss"

# GAP = 0 (uncertainty), NONGAP = 1
meta_params = {
    "lr": 0.1,
    "batch_size": 32,
    "scheduler": True,
    "scheduler_step_size": 30,  # 20
    "scheduler_gamma": 0.1,  # 0.7
    "model_params": {
        "pos_weight": None,
        "weight_init": "skip",
        "lambda_l1": 0,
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
    train_dataset = torch.load(
        os.path.join(
            parent_path,
            "data/FOURIERWo_{}dataset.pt".format(agent_name),
        )
    )

    print(
        f"*************** {model_name} on grads from {agent_name} ***********************"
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

    # Create dataset classes and split data
    # if val_size != 0.2:
    #     logger.info(f"Validation size different for the model: {val_size}")
    # train_dataset, val_dataset = train_test_split(
    #     dataset,
    #     test_size=val_size,
    #     random_state=42,  # fixed seed so we can better compared different metamodels
    # )
    # logger.info(
    #     f"Random split seed 42: train size: {len(train_dataset)}, val size: {len(val_dataset)}"
    # )

    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=meta_params["batch_size"],
        shuffle=True,
        collate_fn=normalization if normalize else None,
    )
  
    # val_loader = torch.utils.data.DataLoader(
    #     val_dataset, batch_size=meta_params["batch_size"], shuffle=True
    # )

    # params = meta_params
    model = GapDetector(**meta_params["model_params"])
    optimizer = torch.optim.SGD(model.parameters(), lr=meta_params["lr"])

    logger.info(f" ---- > Model type: {model_name}")
    logger.info("Model parameters: ")
    for k, v in meta_params.items():
        logger.info(f"{k}: {str(v)}")

    # Save the dictionary to a JSON file
    with open(args_dir, "w") as f:
        json.dump(meta_params, f, indent=4)  # 'indent=4' for pretty printing

    logger.info(f"Epochs: {epochs}")
    logger.info(f"Optimizer: {optimizer}")
    logger.info(f"Checkpoint_metric: {checkpoint_metric}")

    train_eval = Training(
        model,
        model_name=model_name,
        optimizer=optimizer,
        scheduler=meta_params["scheduler"],
        step_size=meta_params["scheduler_step_size"],
        gamma=meta_params["scheduler_gamma"],
        base_path=save_dir,
    )
    logger.info(train_eval.print_parameters())

    train_eval.train(
        epochs,
        train_loader,
        valid_loader=None,
        checkpoint_metric=checkpoint_metric,
    )

    # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
    logger.removeHandler(fh)
    fh.close()
    logger.removeHandler(ch)
    ch.close()
