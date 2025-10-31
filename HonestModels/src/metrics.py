import torch
from torch import nn
import torch.nn.functional as F
from sklearn.metrics import f1_score, recall_score, precision_score
import numpy as np


class MetricHandlerSIGMOID(nn.Module):
    """
    For binary classificiation per possible class
    Multi-label classification
    """

    def __init__(self):
        super().__init__()

        self.metrics = {
            "Loss": [],
            "Acc": [],
            "F1": [],
            "Recall_NEG": [],
            "Precision_NEG": [],
            "Recall_POS": [],
            "Precision_POS": [],
        }

    def update_metrics(self, out_eval, y_eval, loss):
        """
        Even if this is a multi-class problem, here I'm just evaluating
        how well it detects that a class is present (1) or not(0)
        So, I'm converting it into a binary problem to compute the relevant metrics.
        Thus, the flatten of both preds and targets.

        The th is always == 0.5, cause it's the sigmoid value for b. b is chosen
        to have meaning (e.g: for cosine similarity, b=0, which corresponds to when the
        2 vectors are orthogonal; b=1 for L2Norm corresponds to when two vectors are separated
        by a vector of norm np.sqrt(dim))
        """
        preds = (out_eval.flatten() > 0.5).float()
        targets = y_eval.flatten()

        assert preds.shape == targets.shape, f"WTF: wrong shapes {preds.shape}, {targets.shape}"

        self.metrics["Acc"].append((preds == targets).cpu().numpy().mean())
        # micro: avregares TP and FP globally, but then (apparently) all metrics will give the same value
        f1_metric = f1_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            average="macro",
            zero_division=0.0,
        )
        # precision and recall for gaps (class=0)
        recall_neg = recall_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            pos_label=0,
            average="binary",
            zero_division=np.nan,
        )
        precision_neg = precision_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            pos_label=0,
            average="binary",
            zero_division=0.0,
        )
        # precision and recall for non gaps (class=1)
        recall_pos = recall_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            pos_label=1,
            average="binary",
            zero_division=np.nan,
        )
        precision_pos = precision_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            pos_label=1,
            average="binary",
            zero_division=0.0,
        )
        # if torch.any(preds == 1):
        #     print(preds, targets)

        self.metrics["F1"].append(f1_metric)
        self.metrics["Recall_NEG"].append(recall_neg)
        self.metrics["Precision_NEG"].append(precision_neg)
        self.metrics["Recall_POS"].append(recall_pos)
        self.metrics["Precision_POS"].append(precision_pos)
        self.metrics["Loss"].append(loss)
        del loss, recall_pos, precision_pos, recall_neg, precision_neg, f1_metric

    def reset_metrics(self):
        self.metrics = {
            "Loss": [],
            "Acc": [],
            "F1": [],
            "Recall_NEG": [],
            "Precision_NEG": [],
            "Recall_POS": [],
            "Precision_POS": [],
        }

    def get_metrics(self):
        return self.metrics


# for multi-classification (w/ softmax)
class MetricHandler(nn.Module):
    def __init__(self):
        super().__init__()

        self.metrics = {"Loss": [], "Acc": [], "F1": [], "Recall": [], "Precision": []}

    def update_metrics(self, out_eval, y_eval, loss):
        if out_eval.dim() > 1:  # multiclass
            preds = out_eval.argmax(1)
            targets = y_eval.argmax(1)
        else:  # binary class (flatten arrays)
            preds = (out_eval > 0.5).float()
            targets = y_eval

        self.metrics["Acc"].append((preds == targets).cpu().numpy().mean())
        # micro: avregares TP and FP globally, but then (apparently) all metrics will give the same value
        f1_metric = f1_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            average="macro",
            zero_division=0.0,
        )
        # zero division: class label does not exist (TP=0) and/or was not predicted at all
        recall = recall_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            average="macro",
            zero_division=np.nan,
        )
        # zero division: class label didn't exist in that batch
        precision = precision_score(
            targets.cpu().numpy(),
            preds.cpu().numpy(),
            average="macro",
            zero_division=0.0,
        )
        # zero division: class label existed as GT, but the model never predicted it. So the recall would be super low, but the
        # precision would be nan (if zero_division = none) and not counted for the macro average (across classes), which would
        # make the precision higher than it should

        self.metrics["F1"].append(f1_metric)
        self.metrics["Recall"].append(recall)
        self.metrics["Precision"].append(precision)
        self.metrics["Loss"].append(loss)
        del loss, precision, recall, f1_metric

    def reset_metrics(self):
        self.metrics = {"Loss": [], "Acc": [], "F1": [], "Recall": [], "Precision": []}

    def get_metrics(self):
        return self.metrics