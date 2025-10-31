import logging
import os
import torch
import json
import pandas as pd
from sklearn.model_selection import train_test_split

from Metamodel import Meta
from train_eval import Training
from dataloader import MetaDataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
save_dir = os.path.join(parent_path, "results")

all_probs = True
gapname = "cifarsynt"  # mnist19
datadir = "MNIST/excluded_1_9/" if "mnist" in gapname else ""
val_identifier = "BG"  # 9 For mnist19
balanced_data = "balanced_"  # ""

random_split = False  # this being true pertains an unbalanced traindataset (cause the full dataset has 2x more gaps than nongaps)
# assert not random_split and val_identifier is not None, "You have to identify how to split the dataset"
val_size = 0.2 if random_split else None

if random_split:
    val_identifier = "seed42"
model_name = (
    f"Meta_{gapname}3_val{val_identifier}"
    if not all_probs
    else f"Meta_{gapname}3_allprobs_val{val_identifier}"
)

pos_w = {"balanced_": None if random_split else 1 / 4, "": 2 if random_split else None}
# the balanced dataset has ~same number of class 1 and 0. Therefore, when we are splitting randomly train-val
# the pos_w in loss should be equal. But, when taking one of the gaps as validation, the training set is going
# to have 2x more 1's than 0's. So, the pos_w shell be 1/2
# The other dataset has ~2x more 0's (gaps) than 1's. So, when taking one of the gaps as val, the training
# gets balanced (pos_w = None if not random_split). When randomly splitting, the pos_w = 2 (cause now the
# 1's are the minority)
n_agents = 8
epochs = 200
LOG_FILENAME = r"training.log"
checkpoint_metric = "val_Loss"

# GAP = 0 (uncertainty), NONGAP = 1
meta_params = {
    "lr": 0.3,
    "batch_size": 32,
    "scheduler": True,
    "scheduler_step_size": 30,  # 20
    "scheduler_gamma": 0.7,  # 0.7
    "model_params": {
        "input_dim": n_agents if not all_probs else n_agents * 10,
        "pos_weight": (
            pos_w[balanced_data]
        ),  # None if training data is balanced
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
    dataset_df = pd.read_csv(
        os.path.join(
            parent_path,
            "data/{}meta_predprobs_{}{}.xlsx".format(datadir, balanced_data, gapname),
        )
    )
    if all_probs:
        allprobs_dataset = torch.load(
            os.path.join(
                parent_path,
                "data/{}meta_allprobs_{}{}.pt".format(datadir, balanced_data, gapname),
            )
        )
    else:
        allprobs_dataset = None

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

    # Create dataset classes and split data
    if random_split:
        if val_size != 0.2:
            logger.info(f"Validation size different for the model: {val_size}")
        dataset = MetaDataset(dataset_df, n_agents, allprobs_dataset=allprobs_dataset)
        train_dataset, val_dataset = train_test_split(
            dataset,
            test_size=val_size,
            random_state=42,  # fixed seed so we can better compared different metamodels
        )
        logger.info(
            f"Random split seed 42: train size: {len(train_dataset)}, val size: {len(val_dataset)}"
        )
    else:  # using one of the gaps as validation
        vl_idx = dataset_df["img_class"][
            dataset_df["img_class"] == val_identifier
        ].index[0]
        train_df = dataset_df.iloc[:vl_idx, :]
        val_df = dataset_df.iloc[vl_idx:, :]
        train_allprobs = allprobs_dataset[:vl_idx] if all_probs else None
        val_allprobs = allprobs_dataset[vl_idx:] if all_probs else None
        train_dataset = MetaDataset(train_df, n_agents, allprobs_dataset=train_allprobs)
        val_dataset = MetaDataset(val_df, n_agents, allprobs_dataset=val_allprobs)
        logger.info(
            f"GAP {val_identifier} as validation: train size: {len(train_dataset)}, val size: {len(val_dataset)}"
        )

    train_loader = torch.utils.data.DataLoader(
        train_dataset, batch_size=meta_params["batch_size"], shuffle=True
    )
    val_loader = torch.utils.data.DataLoader(
        val_dataset, batch_size=meta_params["batch_size"], shuffle=True
    )

    # params = meta_params
    model = Meta(**meta_params["model_params"])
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
        val_loader,
        checkpoint_metric=checkpoint_metric,
    )

    # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
    logger.removeHandler(fh)
    fh.close()
    logger.removeHandler(ch)
    ch.close()
