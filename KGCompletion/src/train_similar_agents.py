import torch
import os
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
import logging
import json

from dataloader import DataProcessor, KGUDataset
from model import KGCModel
from train_eval import Training
from utils import read_data_file, save_datasets, overlap, compare_sets


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()  # os.path.dirname(
save_dir = os.path.join(parent_path, "results")
agent_prefix = "similar_agent_"  # compatible with: addFalse, noREL, fixedDatasets
# Dataset
dataset_name = "WN18RR"
data_path = os.path.join(parent_path, "data/{}".format(dataset_name))
save_used_data_dir = os.path.join(data_path, "used_data/")
os.makedirs(save_used_data_dir, exist_ok=True)
split_name = (
    ""  # choose train/val splits: '' is the one got from train_test_split with seed=42;
)
## TOKENIZER
max_len = 152  # because the entity with largest no of tokens + rel with largets no of tokens + special tokens = 151
bert_model = "bert-base-uncased"
do_lower_case = True  # lower case everything, case we don't care about it
## Training
LOG_FILENAME = r"training.log"
checkpoint_metric = "train_TLoss"
epochs = 200
batch_size = 32

"""
initializations = {
    "skip": "random initialization",
    "jax": "head with all 0's, normal_(module.bias, std=1e-6) for cnn/mlp layers' biases, else 0. xavier_uniform_ for teh rest of the weigths",
    "jax_nlhb": "same as before, but head bias is set to -math.log(self.num_classes)",
    "moco": "uniform_ for W_q, W_k, W_v and xavier_uniform for the rest. Bias = 0",
    "": "normal_(mean=0.0, std=0.02) and bias = 0",
}
"""
name2init = {
    #"xaviernorm": "xaviernormal",
    #"He": "He",
    # "jax": "jax",
    # "jax_nlhb": "jax_nlhb",
    # "moco": "moco",
    # "normal": "",
}
# no seed, so the 2 "random" should be different


def get_data_and_tokenids():
    datafiles = [
        f
        for f in os.listdir(save_used_data_dir)
        if os.path.isfile(os.path.join(save_used_data_dir, f))
    ]
    if len(datafiles) <= 1:
        print(
            " -> Creating and saving entity and relation dicts to be readly used in further runnings."
        )
        proc = DataProcessor(data_path)
        # load datset from file
        dataset, labels, entity_set = read_data_file(save_used_data_dir, "mydata.txt")
        # dataset of unique triplets (unique tail completion)
        new_ent2text = proc.filter_out_enities(entity_set, change_attr=True)
        print(len(proc.ent2text))  # new filtered ent2text

        # Class dicts
        rel_classes_dict = proc.rel_labels
        ent_classes_dict = proc.get_entid2labels(list(proc.ent2text.keys()))

        proc.save_dicts(save_used_data_dir)

        # dataset split
        train_dataset, val_dataset = train_test_split(
            dataset, test_size=0.1, random_state=42
        )
        # SETTING SEED FOR NOW, cause I first want every agent trained w/ the same dataset
        print(
            f"Data size: {len(dataset)}, Train size: {len(train_dataset)}, Val size: {len(val_dataset)}"
        )
        # overlap(train_dataset, val_dataset)
        # _ = compare_sets(train_dataset, val_dataset)

        save_datasets(
            [train_dataset, val_dataset],
            ["train_dataset", "val_dataset"],
            save_used_data_dir,
        )

    else:
        print("Loading ent and rel dictionaries, along with data splits")
        proc = DataProcessor(save_used_data_dir)
        # Class dicts
        rel_classes_dict = proc.rel_labels
        ent_classes_dict = proc.get_entid2labels(list(proc.ent2text.keys()))

        print(f"Loading {split_name} data splits")
        train_dataset, _, _ = read_data_file(
            save_used_data_dir, f"train_dataset{split_name}.txt"
        )
        val_dataset, _, _ = read_data_file(
            save_used_data_dir, f"val_dataset{split_name}.txt"
        )
        print(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
        # overlap(train_dataset, val_dataset)
        # _ = compare_sets(train_dataset, val_dataset)

    # Tokenize all entities and relations already and save it in dicts to be used in the dataloader
    tokenizer = BertTokenizer.from_pretrained(bert_model, do_lower_case=do_lower_case)
    rel2tokenids = proc.get_rel2input(tokenizer)
    ent2tokenids = proc.get_ent2input(tokenizer)
    vocab_size = int(tokenizer.vocab_size)

    return (
        train_dataset,
        val_dataset,
        rel2tokenids,
        ent2tokenids,
        rel_classes_dict,
        ent_classes_dict,
        vocab_size,
    )


if __name__ == "__main__":
    # config log file
    logging.getLogger("matplotlib").setLevel(
        logging.WARNING
    )  # remove matplotlib lines from log file
    logging.getLogger("PIL").setLevel(logging.WARNING)

    (
        train_dataset,
        val_dataset,
        rel2tokenids,
        ent2tokenids,
        rel_classes_dict,
        ent_classes_dict,
        vocab_size,
    ) = get_data_and_tokenids()
    num_rels = int(len(rel_classes_dict.keys()))
    num_tails = int(len(ent_classes_dict.keys()))

    ## DATALOADERS
    train_loader = KGUDataset(
        train_dataset,
        max_len,
        ent2tokenids,
        rel2tokenids,
        ent_classes_dict,
        rel_classes_dict,
    )
    val_loader = KGUDataset(
        val_dataset,
        max_len,
        ent2tokenids,
        rel2tokenids,
        ent_classes_dict,
        rel_classes_dict,
    )

    params = {"batch_size": batch_size, "shuffle": True, "num_workers": 1}

    training_generator = torch.utils.data.DataLoader(train_loader, **params)
    validation_generator = torch.utils.data.DataLoader(val_loader, **params)

    # MODEL
    model_params = {
        "num_layers": 1,
        "d_model": 256,  # 512,
        "num_heads": 4,
        "conv_hidden_dim": 1024,  # 2048,
        "n_rels": num_rels,
        "n_tails": num_tails,
        "hrtproj_dim": 256,
        "tok_vocab_size": vocab_size,
        "type_vocab_size": 2,
        "att_dropout_rate": 0.1,
        "dropout_rate": 0.1,
        "max_seq_len": max_len,
        "no_embed_classtoken": True,
        "train_embedds": True,
        "standard1Dpe": False,
        "add_pos_emb": True,
        "class_token": False,
        "rel_classification": False,
        "add_head_rel": False,
    }

    # TRAIN SAME ARCHOTECTURE, BUT DIFF INITIALIZATIONS
    for name, w_init in name2init.items():
        print(
            f"*************** MODEL INITIALIZED WITH {w_init} ***********************"
        )
        model_params["weight_init"] = w_init
        model_name = f"{agent_prefix}{name}"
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

        logger.info("Model parameters: ")
        for k, v in model_params.items():
            logger.info(f"{k}: {str(v)}")
        logger.info(f"batch size: {batch_size}")

        # Save the dictionary to a JSON file
        with open(args_dir, "w") as f:
            json.dump(model_params, f, indent=4)  # 'indent=4' for pretty printing

        model = KGCModel(**model_params).to(device)

        # TRAIN
        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=0.001,
            betas=(0.9, 0.999),
            eps=1e-08,
            weight_decay=0.000,
        )  # 0.001
        logger.info(f"Epochs: {epochs}")
        logger.info(f"Optimizer: {optimizer}")
        logger.info(f"Checkpoint_metric: {checkpoint_metric}")

        train_eval = Training(
            model, model_name=model_name, optimizer=optimizer, base_path=save_dir
        )
        train_eval.print_parameters()

        train_eval.train(
            epochs,
            training_generator,
            validation_generator,
            checkpoint_metric=checkpoint_metric,
        )

        # Remove the handler at the end of the iteration to avoid duplicate logs in the next iterations
        logger.removeHandler(fh)
        fh.close()
        logger.removeHandler(ch)
        ch.close()
