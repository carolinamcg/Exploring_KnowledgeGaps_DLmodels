import torch
from torch import nn
import torch.nn.functional as F
import numpy as np

from act_functions import CustomSigmoid, ScalarProjActivation
from metrics import MetricHandlerSIGMOID, MetricHandler

## TODO:
# make more than 1 possible head, if I want to try the other possibilities of objective functins
#(normalized dot COSSIM; ScalarDotProjection)


# From MNIST/src/model_SIGMOID.py
# (L2)Norm head
class HumbleModel(nn.Module):
    def __init__(
        self,
        encoder,
        d_model,
        n_classes,
        actfun_a,
        actfun_b,
        large_logits_penal=1 / 3,
        #loss_fn=nn.BCELoss(reduction="none"),
    ):
        super(HumbleModel, self).__init__()
        self.encoder = encoder
        self.classifier = nn.Parameter( ##HEAD
            torch.randn((1, n_classes, d_model)), requires_grad=True
        )

        self.reset_outrepresentation()
        self.act = CustomSigmoid(a=actfun_a, b=actfun_b)
        self.criterion = nn.BCELoss(reduction="none")
        self.large_logits_penal = large_logits_penal
        self.metrics_classif = MetricHandlerSIGMOID()

        weight_init = "rich" # skip, xavier, rich
        if weight_init != "skip":
            if weight_init == "xavier":
                self.apply(self._init_weights)
            else:
                # implementing rich learning initialization taken from chris summerflied's paper
                nn.init.normal_(self.classifier, mean=0.0, std=(1.0 / n_classes) ** 0.5)
                self.apply(self._rich_init)
        else:
            print("Random Initialization")

    def _init_weights(self, module: nn.Module) -> None:
        # Custom weight initialization (e.g., Xavier/Glorot initialization)
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_uniform_(module.weight, mode='fan_in', nonlinearity='relu')
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Conv1d) or isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    #def rich_lazy_init(model, weight_scale=0.1): 
    def _rich_init(self, module: nn.Module) -> None: 
        """
        Initialize network parameters for rich vs. lazy learning regimes.
        
        Args:
            model (nn.Module): PyTorch neural network model.
            weight_scale (float): Variance of Gaussian for weights.
                                - Small (e.g. 0.01) → rich regime
                                - Large (e.g. 3.0) → lazy regime
        """
        weight_scale=0.01
        if isinstance(module, nn.Linear) and module.weight.shape[0] == 1:
            # this self.classifier does not enter here, cause it's a parameter, not a module
            n_h = module.weight.shape[1]  # number of hidden units feeding into output
            nn.init.normal_(module.weight, mean=0.0, std=(1.0 / n_h) ** 0.5)
            if module.bias is not None:
                nn.init.zeros_(module.bias)    
        elif isinstance(module, nn.Linear)  or isinstance(module, nn.Conv2d) or isinstance(module, nn.Conv1d):
            nn.init.normal_(module.weight, mean=0.0, std=weight_scale ** 0.5)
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
        if x.max().item() > 1 or x.min().item() < 0:
            ValueError("Unormalized data")
        x = self.encoder(x)
        self.save_outrepresentation(x)
        rejection_vectors = (x.unsqueeze(1) - self.classifier) / np.sqrt(x.shape[-1])
        rej_norms = rejection_vectors.norm(2, dim=-1)
        return rej_norms

    def compute_loss(self, logits, targets):
        sig_logits = self.act(logits)

        # print(sig_logits.max().item(), sig_logits.min().item())
        # print(sig_logits.dtype, targets.dtype)
        # print(sig_logits.shape, targets.shape)

        loss = (
            self.criterion(sig_logits, targets.float())
            + self.large_logits_penal * logits
        )
        loss = loss.sum(-1).mean()  # sum loss across classes per input
        # then average across the batch's imgs

        self.metrics_classif.update_metrics(sig_logits, targets, loss)
        return loss

    def get_proba(self, logits):
        return self.act(logits)

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


# From MNIST/src/model_SIGMOID.py
# ScalarProj head (cossim * ||u||/||v||)
#TODO: save, get, reset cossim
class AlignedModel(nn.Module):
    def __init__(
        self,
        encoder,
        d_model,
        n_classes,
        actfun_a,
        actfun_b,
        #loss_fn=nn.BCELoss(reduction="none"),
    ):
        super(AlignedModel, self).__init__()
        self.encoder = encoder
        self.classifier = nn.Parameter( ##HEAD
            torch.randn((1, n_classes, d_model)), requires_grad=True
        )

        self.reset_outrepresentation()
        self.act = ScalarProjActivation(a=actfun_a, b=actfun_b)
        self.criterion = nn.BCELoss(reduction="none")
        self.metrics_classif = MetricHandlerSIGMOID()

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
        rejection_vectors = (x.unsqueeze(1) - self.classifier) / np.sqrt(x.shape[-1])
        rej_norms = rejection_vectors.norm(2, dim=-1)
        return rej_norms

    def compute_loss(self, logits, targets):
        sig_logits = self.get_proba(logits)
        loss = self.criterion(sig_logits, targets.float())
        loss = loss.sum(-1).mean()  # sum loss across classes per input
        # then average across the batch's imgs
        self.metrics_classif.update_metrics(sig_logits, targets, loss)
        return loss

    def get_proba(self, logits):
        with torch.no_grad():
            cossim = (
                torch.matmul(self.get_outrepresentation(), self.classifier[0].T)
                / self.classifier.shape[-1]
            )  # ~cossim between input representation and class vectors
            cossim = torch.clip(cossim, max=1, min=-1) # truncate, because this will give values not between 0 and 1 when fed to the activation
                # which with raise an error in the loss    
        logits = self.act(
            cossim, logits
        )
        return logits  

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


#Standard softmax model
class CockyModel(nn.Module):
    def __init__(
        self,
        encoder,
        d_model,
        n_classes,
        #loss_fn=nn.CrossEntropyLoss(reduction="mean"),
    ):
        super(CockyModel, self).__init__()
        self.encoder = encoder
        self.classifier = nn.Linear(d_model, n_classes)

        self.reset_outrepresentation()
        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.metrics_classif = MetricHandler()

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
        loss = self.criterion(logits, targets)
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def get_proba(self, logits):
        return torch.nn.functional.softmax(logits, dim=-1)

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m
    

## L2Norm + softmax and CELoss (multi-class prediction)
## NOT TRAINING WELL!
class HybridModel(nn.Module):
    def __init__(
        self,
        encoder,
        d_model,
        n_classes,
        #loss_fn=nn.BCELoss(reduction="none"),
    ):
        super(HybridModel, self).__init__()
        self.encoder = encoder
        self.classifier = nn.Parameter( ##HEAD
            torch.randn((1, n_classes, d_model)), requires_grad=True
        )

        self.reset_outrepresentation()
        self.criterion = nn.CrossEntropyLoss(reduction="mean")
        self.metrics_classif = MetricHandler()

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
        rejection_vectors = (x.unsqueeze(1) - self.classifier) / np.sqrt(x.shape[-1])
        rej_norms = rejection_vectors.norm(2, dim=-1)
        return rej_norms

    def compute_loss(self, logits, targets):
        #inverse_dist = 1 / (logits + 1e-1) #hen dist=0, inverdist = 10
        #inverse_dist = torch.exp(-logits) #1st models
        inverse_dist = -logits #2nd models
        loss = self.criterion(inverse_dist, targets)
        self.metrics_classif.update_metrics(inverse_dist, targets, loss)
        return loss

    def get_proba(self, logits):
        return torch.nn.functional.softmax(-logits, dim=-1)

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m