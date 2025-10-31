import os
import numpy as np
import json
import torch
from copy import deepcopy
import pandas as pd


### Process h,r,t data
### * Get dict of entities and relations
### * Get corresponding tokens for each
class DataProcessor:
    def __init__(self, data_dir, remove_left_zeros=True) -> None:
        self.ent2text = {}  # from dataset_ent_id to text
        self.ent2inputids = {}  # from dataset_ent_id to input tokens
        self.rel2text = {}  # from dataset_rel_id text
        self.rel2inputids = {}  # from dataset_rel_id to input tokens
        self.kg_vocab = {}  # from dataset_all_id to text
        self.rel_labels = {}  # class labels to datset_rel_id
        self.entid2labels = {}
        self.remove_left_zeros = remove_left_zeros
        self.__set_vocab(data_dir)

    def remove_leading_zeros(self, number_str):
        # Remove leading zeros and return '0' if the string becomes empty
        return number_str.lstrip("0") or "0"

    def __set_vocab(self, data_dir):
        ent2text = self.__set_entities(data_dir)
        rel2text, rel_labels = self.__set_relations(data_dir)
        print(
            f"Total of {len(ent2text.keys())} entities and {len(rel_labels.keys())} relations"
        )
        kg_vocab = {}
        for dict in [ent2text, rel2text]:
            kg_vocab.update(dict)
        self.kg_vocab = kg_vocab
        print(f"Total KG vocab size = {len(kg_vocab.keys())}")
        # return ent2text, rel2text

    def __set_entities(self, data_dir):
        # entity to text and entity to vocab id
        ent2text = {}
        with open(os.path.join(data_dir, "entity2text.txt"), "r") as f:
            ent_lines = f.readlines()
            for i, line in enumerate(ent_lines):
                temp = line.strip().split("\t")
                if self.remove_left_zeros:
                    entid = self.remove_leading_zeros(temp[0])
                else:
                    entid = temp[0]
                ent2text[entid] = temp[1]  # [:end]
                # ent2id[temp[0]] = i
        self.ent2text = ent2text
        # self.ent2id = ent2id
        return ent2text

    def filter_out_enities(self, entity_set, change_attr=True):
        new_ent2text = deepcopy(self.ent2text)
        for ent, _ in self.ent2text.items():
            if ent not in entity_set:
                new_ent2text.pop(ent)
        if change_attr:
            self.ent2text = new_ent2text
        return new_ent2text

    def __set_relations(self, data_dir):
        rel2text, rel_labels = {}, {}
        with open(os.path.join(data_dir, "relation2text.txt"), "r") as f:
            ent_lines = f.readlines()
            for i, line in enumerate(ent_lines):
                temp = line.strip().split("\t")
                rel2text[temp[0]] = temp[1]  # [:end]
                rel_labels[temp[0]] = i
                # rel2id[temp[0]] = i
        self.rel2text = rel2text
        self.rel_labels = rel_labels
        # self.rel2id = rel2id
        return rel2text, rel_labels

    def get_ent2input(self, tokenizer, ext_ent2text=None, ent_max_len=128):
        ent2inputids = {}
        if ext_ent2text is not None:
            for id, text in ext_ent2text.items():
                tokens = tokenizer.tokenize(text)
                input_ids = tokenizer.convert_tokens_to_ids(tokens)
                ent2inputids[
                    id
                ] = input_ids  # [:ent_max_len] #from dataset_ent_id to input tokens
        else:
            for id, text in self.ent2text.items():
                tokens = tokenizer.tokenize(text)
                input_ids = tokenizer.convert_tokens_to_ids(tokens)
                ent2inputids[
                    id
                ] = input_ids  # [:ent_max_len] #from dataset_ent_id to input tokens
        self.ent2inputids = ent2inputids
        return ent2inputids

    def get_rel2input(self, tokenizer, ext_rel2text=None):
        rel2inputids = {}
        if ext_rel2text is not None:
            for id, text in ext_rel2text.items():
                tokens = tokenizer.tokenize(text)
                input_ids = tokenizer.convert_tokens_to_ids(tokens)
                rel2inputids[id] = input_ids  # from dataset_rel_id to input tokens      
        else:
            for id, text in self.rel2text.items():
                tokens = tokenizer.tokenize(text)
                input_ids = tokenizer.convert_tokens_to_ids(tokens)
                rel2inputids[id] = input_ids  # from dataset_rel_id to input tokens
        self.rel2inputids = rel2inputids
        return rel2inputids

    def get_entid2labels(self, entity_set):
        entid2labels = {}
        for i, ent in enumerate(entity_set):
            entid2labels[ent] = i
        self.entid2labels = entid2labels  # from dataset_ent_id to label id
        return entid2labels
    
    def save_dicts(self, path_dir):
        if bool(self.entid2labels): #dict not empty
            data_list, names_list = [self.ent2text, self.rel2text, self.entid2labels], ['entity2text', 'relation2text', 'entid2labels']
        else:
            data_list, names_list = [self.ent2text, self.rel2text], ['entity2text', 'relation2text']
            print(" -> entid2labels not saved, cause it has not been computed yet!!! Run get_entid2labels.")
        for dict, name in zip(data_list, names_list):
            # Open the file in write mode and write each key-value pair
            with open(os.path.join(path_dir, f'{name}.txt'), "w") as file:
                for key, value in dict.items():
                    file.write(f"{key}\t{value}\n")



### Create Dataset to feed to the model
class KGUDataset(torch.utils.data.Dataset):
    def __init__(
        self,
        data,
        max_len,
        ent2inputids,
        rel2inputids,
        tails_labels_dict,
        rel_labels_dict,
        n_token_types = 2,
    ):
        self.ent2inputids = ent2inputids  # from dataset_ent_id to input tokens
        self.rel2inputids = rel2inputids  # from dataset_rel_id to input tokens
        self.data = data  # self.load_tasks_data()
        self.class_tails = tails_labels_dict  # entid2labels
        self.class_rels = rel_labels_dict
        self.max_len = max_len
        self.token_types = np.arange(n_token_types)

    def __len__(self):
        return len(self.data)

    def __convert_triple_to_bert_input(self, h, r, t, tail_prediction=True):
        CLS, SEP = [101], [102]  # for BERT index

        head_tokens = self.ent2inputids[h]
        head = head_tokens + SEP #not adding CLS
        #seg_head = [0] + [1] * len(head_tokens) + [0]
        seg_head = [self.token_types[-2]] * len(head)
        rel_tokens = self.rel2inputids[r]
        rel = rel_tokens + SEP
        #seg_rel = [2] * len(rel_tokens) + [0]
        seg_rel = [self.token_types[-1]] * len(rel)

        if not tail_prediction:
            tail_tokens = self.ent2inputids[t]
            tail = tail_tokens + SEP
            seg_tail = [3] * len(tail) + [0]
            seq = head + rel + tail
            seg_pos = seg_head + seg_rel + seg_tail
        else:
            seq = head + rel
            seg_pos = seg_head + seg_rel
        mask_pos = [1] * len(seq)

        padding = [0] * (self.max_len - len(seq)) #for used tokenizer (BertTokenizer.from_pretrained(bert-base-uncased)), 0 is the [PAD] token ID
        seq += padding
        seg_pos += padding #padding token type id is always 0
        mask_pos += padding

        return (
            torch.tensor(seq[: self.max_len]),
            torch.tensor(seg_pos[: self.max_len]),
            torch.tensor(mask_pos[: self.max_len]),
        )

    ## Missing shuffle
    def __getitem__(self, idx):
        h, r, t = self.data[idx]
        tail_label = torch.tensor(
            self.class_tails[t], dtype=torch.torch.int64
        )  # for tail prediction
        rel_label = torch.tensor(
            self.class_rels[r], dtype=torch.torch.int64
        )  # for tail prediction
        (
            input_tokens,
            token_type_ids,
            attention_mask,
        ) = self.__convert_triple_to_bert_input(h, r, t, tail_prediction=True)
        del h, r, t
        return input_tokens, token_type_ids, attention_mask, (rel_label, tail_label)


"""
#sequence masking
class ChatDoctorDataset(torch.utils.data.Dataset):
    def __init__(self, data, class_dict, n_tokens):
        self.n_tokens = n_tokens #total number of tokens
        self.data = data #self.load_tasks_data()
        self.class_dict = class_dict

    def __len__(self):
        return len(self.data)

    ## Missing shuffle
    def __getitem__(self, idx):
        sequence = self.data[idx]
        cls = torch.tensor(self.class_dict[sequence[2]], dtype=torch.torch.int64) #relation as class for cls 
        seq_input, labels = self.masking(sequence) #already masked and in the token dimension
        del sequence
        return seq_input, (cls, labels)


    def masking(self, sequence):
        seq_len = sequence.shape[-1]
        targets = np.zeros(seq_len) #this will function as a MASK in the loss computation, 
        #where only the non-zero values (masked tokens) will matter
        seq = copy.deepcopy(sequence)

        p = np.random.random(1)
        p_obj = np.random.random(1)

        if p <= 0.8:
            if p_obj <= 1/3: #mask entity1
                seq[0] = self.n_tokens - 1 # [MASK] token is last index; entity1 is at the second position in seq
                idx = 0
            elif p_obj > 1/3 and p_obj<= 2/3: #mask rel
                seq[2] = self.n_tokens - 1 # [MASK] token is last index; rel is at the thrid position in seq
                idx = 2
            else: #mask entity2
                seq[-2] = self.n_tokens - 1 #[MASK] token is last index; entity1 is at the second position
                idx = -2
            targets[idx] = sequence[idx]

        elif (p > 0.8) and (p <= 0.9): #replace token by random token
            rand_token = np.random.randint(0, self.n_tokens - 2) #and - [SEP] and [MASK] that are the last two
            if p_obj <= 1/3: #replace entity1
                seq[0] = rand_token 
                idx = 0
            elif p_obj > 1/3 and p_obj <= 2/3: #replace rel
                seq[2] = rand_token
                idx = 2
            else: #replace entity2
                seq[-2] = rand_token
                idx = -2
            targets[idx] = sequence[idx]

        #else: #no masking      
        del sequence
        return torch.tensor(seq), torch.tensor(targets)
"""
