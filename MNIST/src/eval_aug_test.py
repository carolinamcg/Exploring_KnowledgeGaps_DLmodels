import logging
import os
import torch
import json
import pandas as pd

from model import ViT, MLP, CNN, Conv, MultiLP, GonzaloMLP
from model_SIGMOID import MLP_Norm, MLP_ScalarProj, MLP_COSSIM, Vit_Norm, CNN_Norm
from train_eval import Training
from dataloader import AugmentedMNISTDataset


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()
sigmoid_folder = True ## NEW WITH Sigmoid_Training folder
save_dir = (
    os.path.join(parent_path, "SIGMOID_TRAINING/results")
    if sigmoid_folder
    else os.path.join(parent_path, "results")
)
exclude_folder = "excluded_1_9"
augmented = True
aug_name = "" if augmented else "nonaug"

save_all_probs = False
content = "allprobs" if save_all_probs else ""
# models_names = [
#     "Gonzalo_MLP",
#     "Gonzalo_MLP_SIGMOID",
#     "Gonzalo_MLP_SIGMOID_BCE",
#     "Gonzalo_MLP4",
#     "Gonzalo_MLP4_SIGMOID",
#     "Gonzalo_MLP4_SIGMOID_BCE",
# ]  
models_names = ["cnn_SIGMOID_Normb1"]# ["vit", "mlp", "cnn", "vit_2", "mlp_2", "conv", "vit_3", "multiLP"]
        # "mlp_SIGMOID_COSSIM", "mlp_SIGMOID_Norm_b1", "mlp_SIGMOID_ScalarProj2"
act_fun_sigmoid = ["custom"] #standard if it's the standar sigmoid fuction being used ## NEW WITH Sigmoid_Training folder
            # custom: custom sigmoid (a,b)
weights_loaded = "best_model"
weights_name = "" if weights_loaded == "best_model" else weights_loaded + "_"
LOG_FILENAME = r"testeval_{}_{}{}{}.log".format(aug_name, weights_name, models_names, content)
# I'm saving different log depending on teh content, because, despite shuffle=False, the augmentation
# per image may vary. So, better to save this for a safe study/comparison with the correct pred probs
IMG_SIZE = 28
batch_size = 64


if __name__ == "__main__":
    # config log
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file

    # load dataset
    if augmented:
        dataset = torch.load(
            os.path.join(
                parent_path, "data/MNIST/{}/test_dataset.pt".format(exclude_folder)
            )
        )
        test_dataset = AugmentedMNISTDataset(dataset)
    else:
        test_dataset = torch.load(
            os.path.join(
                parent_path,
                "data/MNIST/{}/test_dataset_normalized.pt".format(exclude_folder),
            )
        )

    test_loader = torch.utils.data.DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,  # VERY IMPORTANT THAT SHUFFLE IS FALSE
    )

    for j, model_name in enumerate(models_names):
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

        if "Norm" in model_name:
            if "vit" in model_name:
                model = Vit_Norm(**params["model_params"])
            elif "cnn" in model_name:
                model = CNN_Norm(**params["model_params"])
            else:
                model = MLP_Norm(**params["model_params"])
        elif "vit" in model_name:
            model = ViT(**params["model_params"])
        # elif "Norm" in model_name: ## NEW WITH Sigmoid_Training folder
        #     model = MLP_Norm(**params["model_params"])
        elif "COSSIM" in model_name:
            model = MLP_COSSIM(**params["model_params"])
        elif "ScalarProj" in model_name:
            model = MLP_ScalarProj(**params["model_params"])  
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
        weights_path = os.path.join(model_dir, "weights/{}.pth".format(weights_loaded))
        no_softmax = True if "SIGMOID" in model_name else False
        targets, preds, preds_prob, all_probs = train_eval.test(
            test_loader,
            load_weights_path=weights_path,
            no_softmax=no_softmax, ## NEW WITH Sigmoid_Training folder
            learning_schema=act_fun_sigmoid[j], ## NEW WITH Sigmoid_Training folder
            save_all_probs=save_all_probs,
        )

        results = {"GT": targets, "Preds": preds, "Pred probs": preds_prob}
        df = pd.DataFrame(results)
        df.to_csv(
            os.path.join(model_dir, f"testeval_{aug_name}_{weights_name}results{content}.xlsx"),
            index=False,
        )

        if all_probs is not None:
            torch.save(
                all_probs, os.path.join(model_dir, f"testeval_{aug_name}_{weights_name}allprobs.pt")
            )

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()

        del targets, preds, preds_prob, df, results
