import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision.transforms import v2

from utils import load_model, l1_penalty
from metrics import MetricHandler

##TODO:
## train for the whole normal dataset (include misclassified examples?)
## train for gaps... how many samples?
## add gardient component to the loss? To force the noise to be aligned with the dL(ŷ)/dx?, 
# L(ŷ) being the loss of the pre_model (maximizing log likel) or the nllloss of this model,
# but the noise here will be inverted: dL/dx < 0 -> minimizing the log likelihood (what we want)
# -> so one should increase the noise to keep decreasing this (x + n = x + (no - dL/dx) )


class AdvAttack(nn.Module):
    def __init__(
        self,
        model_name, 
        input_size, #(in_channels, x_dim, y_dim)
        l1_weight=0.001,
        criterion=True,
        norm_mean=0.1307,
        norm_std=0.3081,
    ) -> None:
        super().__init__()

        self.pre_model = load_model(model_name) #loading a pre-trained model w/ its best weights
        self.dfs_freeze(self.pre_model)
        self.noise = torch.nn.Parameter(torch.ones(input_size), requires_grad=True)
        self.normalize = v2.Normalize((norm_mean,), (norm_std,))
        if criterion:
            #self.criterion = nn.NLLLoss(reduction="mean")
            self.l1_weight = l1_weight
            self.metrics_classif = MetricHandler()

    def dfs_freeze(self, model):
        for name, child in model.named_children():
            for param in child.parameters():
                param.requires_grad = False
            self.dfs_freeze(child)

    def forward(self, x):
        #copy noise for each img in the batch
        noisy_x = self.noise.expand_as(x) + x
        noisy_x = self.normalize(noisy_x)
        logits = self.pre_model(noisy_x)
        del noisy_x
        return logits
    
    def compute_loss(self, logits, targets):
        '''
        Minimize the log likelihood of the correct target -> Maximize the negative log likelihood 
        L1 regularization for the noise: minimum unperceptible noise that can disrupt the classification
        '''
        #output = F.log_softmax(logits, dim=1)
        output = F.softmax(logits, dim=1)
        #nll_loss = self.criterion(output, targets.argmax(1))
        gt_ixs = torch.where(targets==1)
        ll = output[gt_ixs].mean() #softmax probability of the target label shoud be 0
        l1_loss = l1_penalty(self.noise)
        #loss = -nll_loss + self.l1_weight * l1_loss
        loss = 100*ll + self.l1_weight * l1_loss
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


