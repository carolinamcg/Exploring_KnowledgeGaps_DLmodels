
import matplotlib.pyplot as plt
import json
import os
import numpy as np
from copy import deepcopy
import pandas as pd

def plot_history(history, n_epochs, metrics=["Loss"]):
    for metric in metrics:
      # summarize history for accuracy and loss
      legend = []
      for k in history.keys(): 
        if metric in k:
          plt.plot(history[k])
          legend.append(k)
      plt.title('model' + metric)
      plt.ylabel(metric)
      plt.xlabel('epoch')
      plt.legend(legend, loc='upper left')
      plt.show()


### LOAD DATASET
def read_data_file(data_dir, filename):
    triplets, entity_set, tails = [], [], [] # list of triplets, all entities, tails
    with open(os.path.join(data_dir, filename), 'r') as tfile:
        lines = tfile.readlines()
        for i, line in enumerate(lines):
            if i > 0:
                line = line.strip().split(',')
                triplets.append([line[0], line[1], line[2]]) #h,r,t
                entity_set.append(line[0]) #h
                entity_set.append(line[2]) #t
                tails.append(line[2]) #t

    un_entity_set = np.unique(np.asarray(entity_set))
    del entity_set
    return triplets, tails, un_entity_set

# Save used data splits
def save_datasets(datasets, datasets_names, save_dir):
    for data, name in zip(datasets, datasets_names):
        data_df = pd.DataFrame(data, columns=["head", "relation", "tail"])
        data_df.to_csv(os.path.join(save_dir, f'{name}.txt'), index=False)

## Measure the overlap between entities in the same dataset, or between the same entity in different dataset (train and val)
def overlap(train, val):
    heads = [triplet[0] for triplet in train]
    tails = [triplet[-1] for triplet in train]
    entities = heads + tails
    heads_val = [triplet[0] for triplet in val]
    tails_val = [triplet[-1] for triplet in val]
    entities_val = heads_val + tails_val

    legends = ["heads", "tails", "enitites"]
    for i, (train_value, val_value) in enumerate(zip([heads, tails, entities], [heads_val, tails_val, entities_val])):
        unique1 = np.unique(np.asarray(train_value))
        unique2 = np.unique(np.asarray(val_value))
        overlap = 0
        for ent in unique2:
            if ent in unique1:
                overlap += 1
        ent_in_question = legends[i]
        print(
            f"Number of overlapping {ent_in_question}: {overlap}, % wrt train: { (overlap / len(train_value)) * 100}, % wrt val: { (overlap / len(val_value)) * 100}"
        )
        print("\n ----------------------------------------")


def convert2string(data, ent1, ent2):
    return [f"{triplet[ent1]}@{triplet[ent2]}" for triplet in data]

## Analyse dataset uniqueness and the overlap between train and validation
def compare_sets(train, val, ent1=0, ent2=1, ent3=None):
    n_train = len(train)
    n_val = len(val)
    #print(f"Train size = {n_train}; Validation size = {n_val}")

    if ent3 is None:  # compare only based on (h,r)
        pairs_train = convert2string(train, ent1, ent2)
        pairs_val = convert2string(
            val, ent1, ent2
        )

    #print(f"Train size = {len(pairs_train)}; Validation size = {len(pairs_val)}")

    intersect = {}
    count = 0

    unique_samples, _ = np.unique(np.asarray(pairs_train), return_counts=True)
    print(
        f"% of unique {ent1}-{ent2}-{ent3} train samples: {(unique_samples.shape[0] / n_train) * 100}%"
    )
    unique_samples_val, _ = np.unique(np.asarray(pairs_val), return_counts=True)
    print(
        f"% of unique {ent1}-{ent2}-{ent3} val samples: {(unique_samples_val.shape[0] / n_val) * 100}%"
    )
    for pt in unique_samples_val:
        for j, pv in enumerate(pairs_train):
            if pt == pv:
                if pt not in intersect.keys():
                    intersect[pt] = []
                intersect[pt].append(j)  # pos it appears in val dataset
                count += 1

    print(
        f"Number of intersections: {count}, % wrt training dataset: {(count / n_train) * 100}, % wrt val dataset: {(count / n_val) * 100}"
    )
    print(
        f"Number of {ent1}-{ent2}-{ent3} common samples: {len(intersect.keys())}, % wrt training dataset: {(len(intersect.keys()) / n_train) * 100}, % wrt val dataset: {(len(intersect.keys()) / n_val) * 100}"
    )
    return intersect