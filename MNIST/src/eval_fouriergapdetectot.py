import logging
import os
import torch
import json
import pandas as pd
import numpy as np

from GradsFourierModel import GapDetector
from train_eval import Training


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
datasets_names = ["test_mnist", "cifar10", "synt_noisy", "synt", "train_mnist"]
data_lens = [7301, 7856, 6420, -1]
models_names = ["FourierKGAPDectective_NORM"]
normalize = True
agent_name = "mlp"
LOG_FILENAME = r"fourier_{}.log".format(models_names)
batch_size = 1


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

    for model_name in models_names:
        print(
            f"*************** MODEL TO BE EVALUATED: {model_name} ***********************"
        )
        # model_params["weight_init"] = w_init
        model_dir = os.path.join(save_dir, model_name)
        args_dir = os.path.join(model_dir, "args.json")  # args

        with open(os.path.join(model_dir, "args.json"), "r") as fa:
            params = json.load(fa)
            print(params)
        fa.close()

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

        model = GapDetector(**params["model_params"])

        logger.info(
            f" ------------------ Model type: {model_name} -----------------------------"
        )
        logger.info("Model parameters: ")
        for k, v in params.items():
            logger.info(f"{k}: {str(v)}")

        i=0
        for l, dataname in enumerate(datasets_names):
            print(f"EVALUATING on {dataname}")
            if l != len(data_lens)-1:
                train_loader = torch.utils.data.DataLoader(
                    train_dataset[i: i+data_lens[l]],
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=normalization if normalize else None,
                )
                logger.info(
                    f"Evaluating on fouriers of {dataname}, total number of samples={len(train_dataset[i: i+data_lens[l]])}"
                )
                assert len(train_dataset[i: i+data_lens[l]]) == data_lens[l]
            else:
                train_loader = torch.utils.data.DataLoader(
                    train_dataset[i:],
                    batch_size=batch_size,
                    shuffle=True,
                    collate_fn=normalization if normalize else None,
                )
                logger.info(
                    f"Evaluating on fouriers of {dataname}, total number of samples={len(train_dataset[i :])}"
                )
            print(i)
            i = i+data_lens[l]
            train_eval = Training(
                model,
                model_name=model_name,
                optimizer=None,
                base_path=save_dir,
            )
            logger.info(train_eval.print_parameters())

            # Weights to load: best ones
            weights_path = os.path.join(
                model_dir, "weights/{}".format("best_model.pth")
            )
            targets, preds, preds_prob, all_probs = train_eval.test(
                train_loader, load_weights_path=weights_path, save_all_probs=False
            )

            del targets, preds, preds_prob

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()
