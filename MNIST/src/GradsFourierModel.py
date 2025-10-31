import torch
from torch import nn
import torch.nn.functional as F

from metrics import MetricHandlerGAPDETECTOR


class GapDetector(nn.Module):
    def __init__(
        self,
        pos_weight=None,
        weight_init="skip",
        lambda_l1=0,
    ) -> None:
        super().__init__()

        self.conv1 = nn.Sequential(         
            nn.Conv1d(
                in_channels=1,              
                out_channels=1,            
                kernel_size=3,              
                stride=1,                   
                padding=0,  
                dilation=1,                
            ),       
            nn.BatchNorm1d(num_features=1),              
            nn.SiLU(),
            nn.Conv1d(1, 1, 3),                       
            nn.MaxPool1d(kernel_size=2, stride=2),   
        )
        self.conv2 = nn.Sequential(         
            nn.Conv1d(1, 1, 5), 
            nn.BatchNorm1d(num_features=1),    
            nn.SiLU(), 
            nn.Conv1d(1, 1, 5), 
            nn.BatchNorm1d(num_features=1),    
            nn.SiLU(), 
            nn.Conv1d(1, 1, 5),                      
            nn.MaxPool1d(2, 2),                
        )
        self.criterion = nn.BCEWithLogitsLoss(
            reduction="mean", pos_weight=torch.tensor([pos_weight]) if pos_weight is not None else None
        )  # Sigmoid followed by BCELoss
        # pos_weight is the weight of the positive answer (1 = nongap, the least represented in the dataset)
        self.metrics_classif = MetricHandlerGAPDETECTOR()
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
        elif isinstance(module, nn.Conv1d):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        x = x.mean(axis=-1) #(bs, 1)
        return x
    
    def compute_loss(self, logits, targets):
        # targets here are just a value per sample: 0 (gap) or 1 (nongap)
        outs = logits.squeeze(1)
        loss = self.criterion(outs, targets.float())
        if self.lambda_l1 != 0:
            # Calculate L1 penalty (regularization loss)
            l1_penalty = sum(p.abs().sum() for p in self.parameters())
            loss = loss + self.lambda_l1 * l1_penalty   
        self.metrics_classif.update_metrics(torch.nn.functional.sigmoid(outs), targets, loss)
        del outs
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m
