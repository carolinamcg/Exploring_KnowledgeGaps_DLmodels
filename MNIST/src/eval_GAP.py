import logging
import os
import torch
import json
import pandas as pd
import numpy as np

from model import ViT, MLP, CNN, Conv, MultiLP
from train_eval import Training


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
save_dir = os.path.join(parent_path, "results")
dataname = "CIFAR10"  # "SyntImgs" #"MNIST/excluded_1_9"
file = "mycifar10"  # synt #only for non MNIST
data_dir = os.path.join(parent_path, "data/{}".format(dataname))
GAP_mnist = 1 if "MNIST" in dataname else dataname
# No need to define this if the gap set is not a number from MNIST

save_all_probs = True
models_names = [
    "mlp_SIGMOID"
]  # ["vit", "mlp", "cnn", "vit_2", "mlp_2", "conv", "vit_3", "multiLP"]
LOG_FILENAME = r"GAP_{}_{}.log".format(GAP_mnist, models_names)
IMG_SIZE = 28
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
    if "MNIST" in dataname:
        train_set = torch.load(
            os.path.join(
                data_dir,
                "train_GAP_{}_normalized.pt".format(GAP_mnist),
            )
        )
        test_set = torch.load(
            os.path.join(
                data_dir,
                "test_GAP_{}_normalized.pt".format(GAP_mnist),
            )
        )
        dataset = train_set + test_set
    else:
        dataset = torch.load(
            os.path.join(
                data_dir,
                "{}.pt".format(file),
            )
        )

    print(f"EVALUATING on {dataname}")
    gap_loader = torch.utils.data.DataLoader(
        dataset, batch_size=batch_size, shuffle=False
    )  # SHUFFLE HAS TO BE FALSE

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

        if "vit" in model_name:
            model = ViT(**params["model_params"])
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

        logger.info(
            f" ------------------ Model type: {model_name} -----------------------------"
        )
        logger.info("Model parameters: ")
        for k, v in params.items():
            logger.info(f"{k}: {str(v)}")

        train_eval = Training(
            model,
            model_name=model_name,
            optimizer=None,
            base_path=save_dir,
        )
        logger.info(train_eval.print_parameters())

        # Weights to load: best ones
        weights_path = os.path.join(model_dir, "weights/{}".format("best_model.pth"))
        no_softmax = True if "SIGMOID" in model_name else False
        if "MNIST" in dataname:
            targets, preds, preds_prob, all_probs = train_eval.test(
                gap_loader,
                load_weights_path=weights_path,
                no_softmax=no_softmax,
                save_all_probs=save_all_probs,
            )
        else:
            # no point at having targets for gaps outside the mnist class realm
            preds, preds_prob, all_probs = train_eval.inference(
                gap_loader,
                load_weights_path=weights_path,
                no_softmax=no_softmax,
                save_all_probs=save_all_probs,
            )
            targets = list(
                np.loadtxt(os.path.join(data_dir, f"{file}_labels.txt"), dtype=str)
            )

        results = {"GT": targets, "Preds": preds, "Pred probs": preds_prob}
        df = pd.DataFrame(results)
        df.to_csv(os.path.join(model_dir, f"GAP_{GAP_mnist}_results.xlsx"), index=False)
        if all_probs is not None:
            torch.save(
                all_probs, os.path.join(model_dir, f"GAP_{GAP_mnist}_allprobs.pt")
            )
        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()

        del targets, preds, preds_prob, df, results
