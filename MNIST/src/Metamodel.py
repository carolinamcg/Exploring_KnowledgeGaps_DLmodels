import torch
from torch import nn
import torch.nn.functional as F

from metrics import MetricHandler


class Meta(nn.Module):
    def __init__(
        self,
        input_dim,  # 8 pred probs or 80
        pos_weight=None,
        weight_init="skip",
        lambda_l1=0,
    ) -> None:
        super().__init__()

        self.weighted_average = nn.Linear(input_dim, 1)  # for now a single neuron
        self.act = nn.Sigmoid() #THIS IS WRONG! (s***)
        self.criterion = nn.BCEWithLogitsLoss(
            reduction="mean", pos_weight=torch.tensor([pos_weight]) if pos_weight is not None else None
        )  # Sigmoid followed by BCELoss
        # pos_weight is the weight of the positive answer (1 = nongap, the least represented in the dataset)
        self.metrics_classif = MetricHandler()
        self.lambda_l1 = lambda_l1

        if weight_init != "skip":
            self.apply(self._init_weights)
        else:
            print("Random Normalization")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            #nn.init.xavier_uniform_(module.weight)
            nn.init.zeros_(module.weight) #CHANGED
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.weighted_average(x)
        return self.act(x)

    def compute_loss(self, logits, targets):
        # targets here are just a value per sample: 0 (gap) or 1 (nongap)
        outs = logits.squeeze(1)
        loss = self.criterion(outs, targets)
        if self.lambda_l1 != 0:
            # Calculate L1 penalty (regularization loss)
            l1_penalty = sum(p.abs().sum() for p in self.parameters())
            loss = loss + self.lambda_l1 * l1_penalty   
        self.metrics_classif.update_metrics(outs, targets, loss)
        del outs
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m
