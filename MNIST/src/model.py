import torch
from torch import nn
import torch.nn.functional as F
import math

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from ViT import EncoderTransformer
from metrics import MetricHandler, MetricHandlerSIGMOID
from initializations import (
    named_apply,
    get_init_weights_vit,
    trunc_normal_,
    lecun_normal_,
)
from activationfunctions import *

#torch.manual_seed(0)

class ViT(nn.Module):
    def __init__(
        self,
        num_layers,
        d_model,
        num_heads,
        conv_hidden_dim,
        patch_size,
        in_channels=1,
        att_dropout_rate=0.1,
        dropout_rate=0.1,
        max_seq_len=28,
        no_embed_classtoken=True,
        standard1Dpe=True,
        add_pos_emb=True,
        class_token=True,
        n_classes=10,
        weight_init="jax",
    ) -> None:
        super().__init__()

        self.encoder = EncoderTransformer(
            num_layers,
            d_model,
            num_heads,
            conv_hidden_dim,
            patch_size,
            in_channels,
            att_dropout_rate,
            dropout_rate,
            max_seq_len,
            no_embed_classtoken,
            standard1Dpe,
            add_pos_emb,
            class_token,
        )

        self.class_token = class_token
        self.n_classes = n_classes
        self.classifier = nn.Linear(d_model, n_classes)
        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.metrics_classif = MetricHandler()

        # weight_init: 'skip', 'jax', 'jax_nlhb', 'moco', ''
        if weight_init != "skip":
            self.init_weights(weight_init)
        else:
            print("Random Normalization")

    def init_weights(
        self, mode: Literal["jax", "jax_nlhb", "moco", "He", "xaviernormal", ""] = ""
    ) -> None:
        assert mode in ("jax", "jax_nlhb", "moco", "He", "xaviernormal", "")
        head_bias = -math.log(self.n_classes) if "nlhb" in mode else 0.0
        trunc_normal_(self.encoder.pos_embed.pe, std=0.02)
        if self.encoder.cls_token is not None:
            nn.init.normal_(self.encoder.cls_token, std=1e-6)
        # Conv2D initialization
        lecun_normal_(self.encoder.embedding.patch_embeddings.weight)
        nn.init.zeros_(self.encoder.embedding.patch_embeddings.bias)
        print(f"  ---> Initializing now with {mode}")
        named_apply(get_init_weights_vit(mode, head_bias), self)

    def forward(self, x):
        x = self.encoder(x)
        if self.class_token:
            x = x[:, 0, :]
        else:
            x = x.mean(dim=1)  # mean over rows/words/tokens/sequence elements
        logits = self.classifier(x)
        return logits

    def compute_loss(self, logits, targets):
        loss = self.criterion(logits, targets)
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


class MLP(nn.Module):
    def __init__(
        self,
        mlp_hidden,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
        criterion=True,
        no_softmax=False,
        loss_func="MSE",
    ) -> None:
        super().__init__()

        self.encoder = nn.Linear(mlp_in, mlp_hidden)
        self.classifier = nn.Linear(mlp_hidden, n_classes)
        self.no_softmax = no_softmax
        self.reset_outrepresentation()
        if criterion:
            if no_softmax:
                self.prob_act = nn.Sigmoid()
                self.criterion = nn.MSELoss(reduction="none") if loss_func=="MSE" else nn.BCELoss(reduction="none")
                self.metrics_classif = MetricHandlerSIGMOID()
            else:
                self.criterion = nn.CrossEntropyLoss(reduction="mean")
                self.metrics_classif = MetricHandler()

        if weight_init != "skip":
            self.apply(self._init_weights)
        else:
            print("Random Initialization")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight) #xavier_uniform_ CHANGED
            # if module.bias is not None:
            #     nn.init.ones_(module.bias) #CHANGED

    def save_outrepresentation(self, x):
        self.rep = x #img out vector before dot product w/ each class vector is computed
    
    def reset_outrepresentation(self):
        self.rep = None
    
    def get_outrepresentation(self):
        return self.rep

    def forward(self, x):
        x = self.encoder(x.flatten(1))
        self.save_outrepresentation(x)
        logits = self.classifier(x) #dot product of the data vector with each class vector
        return logits

    def compute_loss(self, logits, targets):
        if self.no_softmax:
            logits = self.prob_act(logits)
            distance = self.criterion(logits, targets.float())
            loss = distance.sum(-1).mean() 
            #summing distances across classes per input (cause each distance per class should be minimized to 0)
            #and then averaging across inputs
        else:
            loss = self.criterion(logits, targets.float())
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


class MultiLP(nn.Module):
    def __init__(
        self,
        mlp_hidden,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
    ) -> None:
        super().__init__()

        self.encoder = nn.Sequential(
            nn.Linear(mlp_in, mlp_hidden),
            nn.SiLU(),
            nn.Dropout(0.1),
            nn.Linear(mlp_hidden, mlp_hidden*2),
            nn.LayerNorm(normalized_shape=mlp_hidden*2),
            nn.Tanh()
            )
        self.classifier = nn.Linear(mlp_hidden*2, n_classes)
        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.metrics_classif = MetricHandler()

        if weight_init != "skip":
            self.apply(self._init_weights)
        else:
            print("Random Normalization")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, x):
        x = self.encoder(x.flatten(1))
        logits = self.classifier(x)
        return logits

    def compute_loss(self, logits, targets):
        loss = self.criterion(logits, targets)
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m
    

class GonzaloMLP(nn.Module):
    def __init__(
        self,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
        original=True,
        no_softmax=False,
        loss_func="BCE", #MSE
    ) -> None:
        super().__init__()

        #original
        if original:
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(mlp_in, 5000),
                nn.ReLU(),
                nn.Linear(5000, 2000),
                nn.ReLU(),
                nn.Linear(2000, 500),
                nn.ReLU()
                )
        else:
            #non-overfitting one (MLP4)
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(mlp_in, 1000),
                nn.BatchNorm1d(1000),
                nn.ReLU(),
                nn.Dropout(p=0.5),
                nn.Linear(1000, 500),
                nn.BatchNorm1d(500),
                nn.ReLU()
                )
        
        self.classifier = nn.Linear(500, n_classes)
        self.no_softmax = no_softmax
        if no_softmax:
            self.prob_act = nn.Sigmoid()
            self.criterion = nn.MSELoss(reduction="none") if loss_func=="MSE" else nn.BCELoss(reduction="none")
            self.metrics_classif = MetricHandlerSIGMOID()
        else:
            self.criterion = nn.CrossEntropyLoss(reduction="mean")
            self.metrics_classif = MetricHandler()

        if weight_init != "skip":
            self.apply(self._init_weights)
        else:
            print("Random Initialization")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def save_outrepresentation(self, x):
        self.rep = (
            x  # img out vector before dot product w/ each class vector is computed
        )

    def reset_outrepresentation(self):
        self.rep = None

    def get_outrepresentation(self):
        return self.rep

    def forward(self, x):
        x = self.encoder(x)
        self.save_outrepresentation(x)
        logits = self.classifier(x)
        return logits

    def compute_loss(self, logits, targets):
        if self.no_softmax:
            logits = self.prob_act(logits)
            distance = self.criterion(logits, targets.float()) 
            #penal = torch.ones(targets.shape)
            #penal[targets==1] = 100
            loss = distance.sum(-1).mean() #(penal * distance
            #summing distances across classes per input (cause each distance per class should be minimized to 0)
            #and then averaging across inputs
        else:
            loss = self.criterion(logits, targets)
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m



# https://github.com/pytorch/examples/blob/main/mnist/main.py
class CNN(nn.Module):
    def __init__(
        self,
        conv1=(32, 3, 1),
        conv2=(64, 3, 1),
        in_channels=1,
        fc1_in=9216,
        fc1_out=128,
        n_classes=10,
        dropout=True,
        silu=True,
        big_cnn=False,
        weight_init="skip",
    ):
        super(CNN, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, conv1[0], conv1[1], conv1[2]
        )  # in_channels, out_channels, kernel_size, stride
        self.conv2 = nn.Conv2d(conv1[0], conv2[0], conv2[1], conv2[2])
        self.max_pool = nn.MaxPool2d(2, stride=None)
        self.act = nn.SiLU() if silu else nn.ReLU()
        self.dropout1 = nn.Dropout(0.25) if dropout else nn.Identity()
        self.dropout2 = nn.Dropout(0.5) if dropout else nn.Identity()

        if big_cnn:
            self.fc1 = nn.Sequential(
                nn.Linear(fc1_in, fc1_out*8),
                nn.ReLU(),
                nn.Linear(fc1_out*8, fc1_out),
                nn.ReLU(),
            )
        else:
            self.fc1 = nn.Linear(fc1_in, fc1_out)

        self.classifier = nn.Linear(fc1_out, n_classes)
        self.criterion = nn.NLLLoss(reduction="mean")
        self.metrics_classif = MetricHandler()

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.max_pool(x)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout2(x)  # don't really like it, but I'll allow it
        logits = self.classifier(x)
        return logits

    def compute_loss(self, logits, targets):
        output = F.log_softmax(logits, dim=1)
        loss = self.criterion(output, targets.argmax(1))
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m
    


#https://medium.com/@nutanbhogendrasharma/pytorch-convolutional-neural-network-with-mnist-dataset-4e8a4265e118
class Conv(nn.Module):
    def __init__(self):
        super(Conv, self).__init__()
        self.conv1 = nn.Sequential(         
            nn.Conv2d(
                in_channels=1,              
                out_channels=16,            
                kernel_size=3,              
                stride=1,                   
                padding=2,                  
            ),  
            nn.BatchNorm2d(num_features=16),                         
            nn.SiLU(),                      
            nn.MaxPool2d(kernel_size=2),   
            nn.Dropout(0.2)
        )
        self.conv2 = nn.Sequential(         
            nn.Conv2d(16, 16, 3, 1, 2), 
            nn.BatchNorm2d(num_features=16),      
            nn.SiLU(),                      
            nn.MaxPool2d(2),                
        )
        # fully connected layer, output 10 classes
        self.classifier = nn.Linear(16 * 8 * 8, 10)
        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.metrics_classif = MetricHandler()

    def forward(self, x):
        x = self.conv1(x)
        x = self.conv2(x)
        # flatten the output of conv2 to (batch_size, 32 * 7 * 7)
        x = x.view(x.size(0), -1)       
        output = self.classifier(x)
        return output
    
    def compute_loss(self, logits, targets):
        loss = self.criterion(logits, targets)
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m