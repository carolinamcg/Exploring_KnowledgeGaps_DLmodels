import torch
import os
import numpy as np
import random
from sklearn.model_selection import train_test_split
from transformers import BertTokenizer
import logging
import json

# from imp import reload
# reload(logging)

from dataloader import DataProcessor, KGUDataset
from model import KGCModel, KGCBERTModel
from train_eval import Training
from utils import read_data_file, save_datasets, overlap, compare_sets

## TODO:
## training is too slow (is it the eh+er computation and all the mask fillin?)
## -> solution: isolate the head and rel tokens or positions in the dataloader?
## classify rel seems to be easy (as expected, of course) -> drop it (I just added it to see if it could
# force outputed rel embedding vectors of the same class to be always the same, or at least similar)
# but I was expecting it to not make such a difference in that department, The best way would be contrastive
# learning. But I also don't know if I should force this

## VACC sucks
# -> there might be ent in validation that never appear in trainin: 40/50%, doens't explain acc ~0
# -> there's NO intersection of pairs h@r between train and val -> this is a hard validation set
# Solutions:
## Invert triplets and rel^-1 to have more data
## Do the valid/not valid task and/or Contrastive Learning (between CLS vectors or between tail embedding
# vector, but the latter only makes sense if we have another encoder to learn embeddings from the tails to have
# something to approximate the vector to)
## Try with pre-trained BERT -> a bit better at the beggining, at e much better
## OR JUST let it overfit on the training dataset, Just check that it can predict the tail entity for
# the training and forget the validation -> ASK GONZALO (because, with the unique dataset, validation
# dataset can be hard)

## if CLS is used should have != token type ids

## TODO:
## best way to make the agents/"Model copies"?
## measures of consistency


random.seed(42)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()  # os.path.dirname(
save_dir = os.path.join(parent_path, "results")
model_name = "ATTEMPT0_addFalse_noRel_fixedDatasets_noweightinit"
pretrained_BERT = False
if "KGCBERTModel" in model_name:
    pretrained_BERT = True
model_dir = os.path.join(save_dir, model_name)
os.makedirs(model_dir, exist_ok=True)
args_dir = os.path.join(model_dir, "args.json")  # args
# Dataset
dataset_name = "WN18RR"
data_path = os.path.join(parent_path, "data/{}".format(dataset_name))
save_used_data_dir = os.path.join(data_path, "used_data/")
os.makedirs(save_used_data_dir, exist_ok=True)
split_name = (
    ""  # choose train/val splits: '' is the one got from train_test_split with seed=42;
)
#'_commontails' is the one made i data_analysis_creation notebook, where all tails in validation have been seen
# as tails in train (both are made from mydata.txt)
# NOTE: maybe the tails in val should be heads in train? Would that improve it more? Not sure
## TOKENIZER
max_len = 152  # because the entity with largest no of tokens + rel with largets no of tokens + special tokens = 151
bert_model = "bert-base-uncased"
do_lower_case = True  # lower case everything, case we don't care about it
## Training
LOG_FILENAME = r"training.log"
checkpoint_metric = "train_TLoss"
epochs = 200
batch_size = 32


if __name__ == "__main__":
    # logging.basicConfig(
    #    filename=os.path.join(model_dir, LOG_FILENAME), level=logging.DEBUG
    # )
    logging.getLogger('matplotlib').setLevel(logging.WARNING) #remove matplotlib lines from log file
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
        num_rels = int(len(rel_classes_dict.keys()))
        ent_classes_dict = proc.get_entid2labels(list(proc.ent2text.keys()))
        num_tails = int(len(ent_classes_dict.keys()))

        proc.save_dicts(save_used_data_dir)

        # dataset split
        train_dataset, val_dataset = train_test_split(
            dataset, test_size=0.1, random_state=42
        )
        # SETTING SEED FOR NOW, cause I first want every agent trained w/ the same dataset
        logger.info(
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
        num_rels = int(len(rel_classes_dict.keys()))
        ent_classes_dict = proc.get_entid2labels(list(proc.ent2text.keys()))
        num_tails = int(len(ent_classes_dict.keys()))

        logger.info(f"Loading {split_name} data splits")
        train_dataset, _, _ = read_data_file(
            save_used_data_dir, f"train_dataset{split_name}.txt"
        )
        val_dataset, _, _ = read_data_file(
            save_used_data_dir, f"val_dataset{split_name}.txt"
        )
        logger.info(f"Train size: {len(train_dataset)}, Val size: {len(val_dataset)}")
        overlap(train_dataset, val_dataset)
        _ = compare_sets(train_dataset, val_dataset)

    # Tokenize all entities and relations already and save it in dicts to be used in the dataloader
    tokenizer = BertTokenizer.from_pretrained(bert_model, do_lower_case=do_lower_case)
    rel2tokenids = proc.get_rel2input(tokenizer)
    ent2tokenids = proc.get_ent2input(tokenizer)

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

    if not pretrained_BERT:
        # MODEL
        model_params = {
            "num_layers": 1,
            "d_model": 256,  # 512,
            "num_heads": 4,
            "conv_hidden_dim": 1024,  # 2048,
            "n_rels": num_rels,
            "n_tails": num_tails,
            "hrtproj_dim": 256,
            "tok_vocab_size": int(tokenizer.vocab_size),
            "type_vocab_size": 2,
            "att_dropout_rate": 0.1,
            "dropout_rate": 0.1,
            "max_seq_len": max_len,
            "no_embed_classtoken": True,
            "train_embedds": True,
            "standard1Dpe": False,
            "add_pos_emb": True,
            "class_token": False,
            "weight_init": 'skip',
            "rel_classification": False,
            "add_head_rel": False,
        }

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

    else:
        model = KGCBERTModel(
            768,
            768,
            num_rels,
            num_tails,
            bert_model,
            os.path.join(parent_path, "models/"),
            add_head_rel = False,
        )  # d_model, hrtproj_dim, n_rels, n_tails, bert_model
        model.to(device)

        train_eval = Training(
            model, model_name=model_name, optimizer=None, base_path=save_dir
        )  # we need the Noamptimizer here, cause pretrained BERT model does not used pre-Layernorm
        train_eval.print_parameters()

        logger.info(f"Epochs: {epochs}")
        logger.info(
            "Optimizer: Noamp -> d_model=768, factor=2, warmup_rate=0.2, lr=0.003, betas=(0.9, 0.99), eps=1e-9, weight_decay=0.0"
        )
        logger.info(f"Checkpoint_metric: {checkpoint_metric}")

        logger.info("Training pre-trained BERT model")
        train_eval.train(
            epochs,
            training_generator,
            validation_generator,
            checkpoint_metric=checkpoint_metric,
            d_model=768,
            factor=2,
            warmup_rate=0.2,
            lr=0.003,
            betas=(0.9, 0.99),
            eps=1e-9,
            weight_decay=0.0,
            save_plots=True,
        )
