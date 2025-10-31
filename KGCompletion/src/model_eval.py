## TODO:
## best way to make the agents/"Model copies"?
## measures of consistency

import torch 
import os
import random
import numpy as np
from transformers import BertTokenizer
import logging
#from imp import reload

from dataloader import DataProcessor, KGUDataset
from model import KGCModel, KGCBERTModel
from train_eval import Training
from utils import read_data_file, overlap, compare_sets

random.seed(42)

device = torch.device("cuda" 
                      if torch.cuda.is_available() else "cpu")

parent_path = os.getcwd()  # os.path.dirname(
save_dir = os.path.join(parent_path, "results")
model_name = "ATTEMPT0_addFalse_noRel_fixedDatasets"
model_dir = os.path.join(save_dir, model_name)
os.makedirs(model_dir, exist_ok=True)
# Dataset
dataset_name = "WN18RR"
data_path = os.path.join(parent_path, "data/{}".format(dataset_name))
save_used_data_dir = os.path.join(data_path, "used_data/")
os.makedirs(save_used_data_dir, exist_ok=True)
# Tokenizer
max_len = 152 #because the entity with largest no of tokens + rel with largets no of tokens + special tokens = 151
bert_model = 'bert-base-uncased'
do_lower_case = True

# Weights to load: best ones
weights_path = os.path.join(model_dir, "weights/{}".format("best_model.pth"))

if __name__ == "__main__":
    #LOG_FILENAME = r'training.log'
    #logging.basicConfig(filename=os.path.join(model_dir, LOG_FILENAME), level=logging.DEBUG)
    logger = logging.getLogger("")
    logger.setLevel(logging.DEBUG)

    # create file handler which logs even debug messages
    fh = logging.FileHandler(os.path.join(model_dir, "eval_on_train.log"))
    fh.setLevel(logging.DEBUG)
    logger.addHandler(fh)

    print("Loading ent and rel dictionaries, along with data splits")
    proc = DataProcessor(save_used_data_dir)
    # Class dicts
    rel_classes_dict = proc.rel_labels
    num_rels = int(len(rel_classes_dict.keys()))
    ent_classes_dict = proc.get_entid2labels(list(proc.ent2text.keys()))
    num_tails = int(len(ent_classes_dict.keys()))

    train_dataset, _, _ = read_data_file(save_used_data_dir, "train_dataset.txt")
    #val_dataset, _, _ = read_data_file(save_used_data_dir, "val_dataset.txt")
    logger.info(f"Train size: {len(train_dataset)}")
    #overlap(train_dataset, val_dataset)
    #_ = compare_sets(train_dataset, val_dataset)

    # Tokenize all entities and relations already and save it in dicts to be used in the dataloader
    tokenizer = BertTokenizer.from_pretrained(bert_model, do_lower_case=do_lower_case)
    rel2tokenids = proc.get_rel2input(tokenizer)
    ent2tokenids = proc.get_ent2input(tokenizer)

    ## DATALOADERS
    train_loader = KGUDataset(train_dataset, max_len, ent2tokenids, rel2tokenids, ent_classes_dict, rel_classes_dict)
    #val_loader = KGUDataset(val_dataset, max_len, ent2tokenids, rel2tokenids, ent_classes_dict, rel_classes_dict)

    params = {'batch_size': 32,
        'shuffle': False,
        'num_workers': 1}

    training_generator = torch.utils.data.DataLoader(train_loader, **params)
    #validation_generator = torch.utils.data.DataLoader(val_loader, **params)

    model_params = {"num_layers":1, "d_model": 256, "num_heads": 4, "conv_hidden_dim": 1024,
                 "n_rels": num_rels, "n_tails": num_tails, "hrtproj_dim": 256, 
                 "tok_vocab_size": int(tokenizer.vocab_size), "type_vocab_size": 2,
                 "att_dropout_rate": 0.1, "dropout_rate": 0.1,
                 "max_seq_len": max_len, "no_embed_classtoken": True, "train_embedds": True,
                 "standard1Dpe": False, "add_pos_emb": True, "class_token": False, "weight_init": True,
                 "rel_classification": False, "add_head_rel":False}

    logger.info("Model parameters: ")
    for k, v in model_params.items():
        logger.info(f"{k}: {str(v)}")

    model = KGCModel(**model_params).to(device)
    #model = KGCBERTModel(768, 768, num_rels, num_tails, bert_model, os.path.join(data_path, "models/")) #d_model, hrtproj_dim, n_rels, n_tails, bert_model
    #model.to(device)

    train_eval = Training(model, model_name=model_name, optimizer=None, base_path=save_dir)
    #train_eval = Training(model, epochs, model_name=model_name, optimizer=None, base_path=save_dir)   
    train_eval.print_parameters()

    targets, preds, preds_prob = train_eval.test(training_generator, load_weights_path=weights_path)

    wrong_preds = []
    for i_batch, (gt_b, p_b) in enumerate(zip(targets, preds)):
        x = np.where(gt_b != p_b)[0]
        if x.size != 0:
            for triplet_ix in x:
                prob = preds_prob[i_batch][triplet_ix]
                wrong_preds.append((i_batch, triplet_ix, prob))
                # idx in non-batched dataset = triplet_ix + (i_batch*batch_size)
    print(wrong_preds)
    logger.info(f"Wrong model predictions (batch_ix, sample_ix, pred_prob) - for batch_size={params['batch_size']}: \n")
    logger.info(wrong_preds)
                



