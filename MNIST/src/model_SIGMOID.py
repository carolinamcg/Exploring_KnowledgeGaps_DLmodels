import torch
from torch import nn
import torch.nn.functional as F
import numpy as np
import math

try:
    from typing import Literal
except ImportError:
    from typing_extensions import Literal

from metrics import MetricHandlerSIGMOID
from ViT import EncoderTransformer
from initializations import (
    named_apply,
    get_init_weights_vit,
    trunc_normal_,
    lecun_normal_,
)
from activationfunctions import *

"""
I'm two steps ahead!!! 1st I need to understand why everyone uses softmax + CELoss.
Is the performance better? It learns better? Or just because it is esier to compute (cause,
w/ softmax, we squash the other probs and just need to compute the loss on the target one)
Or is it just because in terms of applications, we want a deterministic output?


Why am I worried about the alignment between image representations and the class vectors?
- Check TSNES again - was it because of lack of alignement here?
- But if the acc holds for test mnist, why should I care for now?
- If the acc holds, this could be the next step to make the embedding space more interpretable,
easier to find different types of gaps,...

Proposition for this next step (if needed):
( ~CL, structuring the embedding space, so gaps can be spot as far away and/or poor aligned with every known class)

scalar_projection_proportion of u onto v = cosine_sim * (||u|| / ||v||)
if cosine_sim <= 0, the vectors are orthogonal or in opposite directions
If cosine_sim > 0, scalar_proj can be ~1 even if the vectors are not aligned, but because of u being larger
than v...
And if cosine_sim == 1, u might be too short or too long and therefore be far away from the class vector (which here
I see as the centroid of the class cluster)

So, I need a loss with two parts: 
    1. for gt label = 0, force scalar_projection_proportion <= 0
    2. for gt_label == 1: 
        a. loss = eliptic 3D paraboloid centered in (1,1): 
            (cosine_sim - 1)**2 / a**2 + (ratio_norms - 1)**2 / b**2  
            **MAYBE I CAN JUST TRAIN WITH THIS FORMULA: inverted for gt==0 - if I want aligned but far away vectors
            to be gaps as well**
        b. loss = log(2/(cosine_im + 1 + eps)) + -np.exp(-(ratio_norms - 1) ** 2 / b ** 2) (+1, if I want to have the minimum_loss==0)

HOW would I define the prob of belonging to a class or not?
    1. cosine_im**2 *np.exp(-(ratio_norms-1)**2)
    2. Or just assuming a th for cosine_sim and ratios (cause at the end sigmoid is not a probability, it's a hack.
    Softmax is a probability dist, cause it's sums to 1, but it's forced)
how to have a radius around each centroid/class vector?

"""

""" 
#TODO: Change the loss computation to one of the previous (more efficient, cause we can obtain the
# scalar_proj from the cosine_sim and they're related)
class ClassClusterLoss(nn.Module):
    def __init__(self, margin=0, w_align=1, w_distance=1):
        super(ClassClusterLoss, self).__init__()
        self.margin = margin #for cosine similarity: margin=-0.2 means that the cossim for non-classes has to be at least -0.2 
        self.smooth_l1_loss = nn.SmoothL1Loss(reduction="none")
        self.w_align = w_align
        self.w_distance = w_distance

    def forward(self, cosinesim, scalar_proj, targets):
        
        #targets = (bs, n_classes) filled with 0's and 1 (one_hot encoded labels)
        
        cossim_loss = targets*(1 - cosinesim) + (1-targets)*torch.max(0, cosinesim - self.margin) #alignment loss
        cossim_loss

        cluster_distance_loss = self.smooth_l1_loss(scalar_proj, targets.float())

        loss = self.w_distance*cluster_distance_loss.sum(-1).mean() + self.w_align*cossim_loss.sum(-1).mean()
        # sum of these losses across classes for each sample (force each sample to be aligned and close to the
        # GT class vector, but far away and at least orthogonal to the others)

        return loss

class MLP(nn.Module):
    def __init__(
        self,
        mlp_hidden,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
        criterion=True,
        margin=0, 
        w_align=1, 
        w_distance=1
    ) -> None:
        super().__init__()

        self.encoder = nn.Linear(mlp_in, mlp_hidden)
        self.classifier = nn.Parameter(torch.randn((1, mlp_hidden, n_classes)), requires_grad=True)
        self.reset_outrepresentation()
        if criterion:
            self.criterion = ClassClusterLoss(margin, w_align, w_distance)
            self.metrics_classif = MetricHandlerSIGMOID()

        if weight_init != "skip":
            self.apply(self._init_weights)
        else:
            print("Random Normalization")

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def save_outrepresentation(self, x):
        self.rep = x #img out vector before dot product w/ each class vector is computed
    
    def reset_outrepresentation(self):
        self.rep = None
    
    def get_outrepresentation(self):
        return self.rep

    def forward(self, x):
        x = self.encoder(x.flatten(1))
        self.save_outrepresentation(x)
        return x
    
    def cossinesimilarity(self, x, eps=10e-10):
        class_norms = self.classifier.norm(p=2, dim=-1) # (1, 10)
        x_norm = x.norm(p=2, dim=-1) # 64 * 1
        dot = torch.matmul(self.classifier, x.T) #(bs, n_classes) = dot product
        cosinesim = dot / (torch.matmul(x_norm, class_norms) + eps) # (bs, n_classes

        scalar_proj_norm = (dot / class_norms**2) #projection of each x to each class vector
        scalar_proj = gaussian_activation(scalar_proj_norm, b=self.cluster_radius)

    def compute_loss(self, logits, targets):

        loss = self.criterion(logits, targets.float())
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m
"""


class CustomSigmoid(nn.Module):
    def __init__(self, a=5, b=1.5):  # a=2, b=-3
        super(CustomSigmoid, self).__init__()
        self.a = a  # if negative, sigmoid has the usual shape, otherwise it's inverted
        self.b = b

    def forward(self, x):
        """
        This sigmoid curve is inverted, so high positive values saturate at 0, and
        values <=0 saturate at 1. So, for gt label == 1, the predicted logits need
        to be 0, such that in BCE loss=-1*log(sigmoid(z))=-1*log(1)=0
        """
        return 1 / (1 + torch.exp(self.a * (x - self.b)))


class MLP_Norm(nn.Module):
    def __init__(
        self,
        mlp_hidden,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
        gonzalo_encoder=False,
        criterion=True,
        a=5,
        b=1.5,
    ) -> None:
        super().__init__()

        if gonzalo_encoder:
            self.encoder = nn.Sequential(
                nn.Flatten(),
                nn.Linear(mlp_in, 5000),
                nn.ReLU(),
                nn.Linear(5000, 2000),
                nn.ReLU(),
                nn.Linear(2000, 500),
                nn.ReLU()
                )
            mlp_hidden = 500
        else:
            self.encoder = nn.Linear(mlp_in, mlp_hidden)
        self.classifier = nn.Parameter(
            torch.randn((1, n_classes, mlp_hidden)), requires_grad=True
        )
        # self.affine_matrix = nn.Parameter(torch.eye(mlp_hidden, mlp_hidden).expand(n_classes, -1, -1), requires_grad=False)
        # (n_classes, dim+1, dim)
        self.reset_outrepresentation()
        if criterion:
            self.act = CustomSigmoid(a=a, b=b)
            self.criterion = nn.BCELoss(reduction="none")
            self.metrics_classif = MetricHandlerSIGMOID()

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

    """
    THIS IS MUCH SLOWER THAN BROADCASTING (NEVERMIND)
    def compute_rejection(self, x):
        bs, dim = x.shape
        new_x = torch.ones((bs, dim+1)) * -1
        new_x[:, :-1] = x #(bs, dim+1)
        affine_matrix = self.affine_matrix.clone()
        affine_matrix[:, :, -1, :] = self.classifier[0]
        rejection_vectors = torch.matmul(new_x, affine_matrix).squeeze(0).permute(1, 0, 2) / np.sqrt(dim) #(n_classes, bs, dim)
        rej_norms = rejection_vectors.norm(2, dim=-1)
        return rej_norms

    1s faster than the other, but still slow
    def compute_rejection(self, x):
        bs, dim = x.shape
        # Add bias term to input x
        new_x = torch.cat([x, torch.ones(bs, 1, device=x.device) * -1], dim=1)
        
        # Prepare the affine matrix
        #affine_matrix = self.affine_matrix.clone()

        # Add classifier weights and bias to the affine matrix
        affine_matrix = torch.cat([self.affine_matrix, self.classifier[0].unsqueeze(1)], dim=1)
        
        # Compute rejection vectors efficiently using batch matrix multiplication
        rejection_vectors = torch.matmul(new_x, affine_matrix)
        
        # Compute rejection norms
        rej_norms = rejection_vectors.norm(2, dim=-1).T / dim ** 0.5
        
        return rej_norms
    """

    def forward(self, x):
        x = self.encoder(x.flatten(1))
        self.save_outrepresentation(x)
        rejection_vectors = (x.unsqueeze(1) - self.classifier) / np.sqrt(x.shape[-1])
        rej_norms = rejection_vectors.norm(2, dim=-1)
        return rej_norms

    def compute_loss(self, logits, targets):
        sig_logits = self.act(logits)
        loss = self.criterion(sig_logits, targets.float()) + (1 / 3) * logits
        loss = loss.sum(-1).mean()
        self.metrics_classif.update_metrics(sig_logits, targets, loss)
        return loss
    
    def get_proba(self, logits):
        return self.act(logits) 

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


class MLP_COSSIM(nn.Module):
    def __init__(
        self,
        mlp_hidden,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
        criterion=True,
        a=5,
        b=1,
    ) -> None:
        super().__init__()

        self.encoder = nn.Linear(mlp_in, mlp_hidden)
        self.classifier = nn.Parameter(
            torch.randn((mlp_hidden, n_classes)), requires_grad=True
        )
        # similar epoch time as nn.Linear(mlp_hidden, n_classes)
        self.reset_outrepresentation()
        if criterion:
            self.act_dot = CustomSigmoid(a=-5, b=0)
            # self.act_vrn = CustomSigmoid(a=a, b=b)
            self.criterion = nn.BCELoss(reduction="none")
            self.metrics_classif = MetricHandlerSIGMOID()

        if weight_init != "skip":
            self.apply(self._init_weights)
        else:
            print("Random Normalization")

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
        x = self.encoder(x.flatten(1))
        self.save_outrepresentation(x)
        x = torch.matmul(x, self.classifier) / x.shape[-1]  # ~normalized
        return x

    def compute_loss(self, logits, targets):
        logits = self.act_dot(logits)  # normal sigmoid orienation, but adjust a and b
        # computing rej vectors only for the target classes
        # gt_class_vectors = torch.matmul(targets.float(), self.classifier.T) # (bs, d_model)
        # rejection_vectors = (self.rep - gt_class_vectors) / np.sqrt(gt_class_vectors.shape[-1])
        # rej_norms = rejection_vectors.norm(2, dim=-1)
        # vrn_logits = self.act_vrn(rej_norms) # (bs)
        # for the target classes, not only the vectors have to be aligned, but
        # they have to be close to each other -> rej_norm = 0 -> vrn_logit=1
        # logits[torch.where(targets==1)] *= vrn_logits
        loss = (
            self.criterion(logits, targets.float()).sum(-1).mean()
        )  # + rej_norms.sum()
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss
    
    def get_proba(self, logits):
        return self.act_dot(logits)

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


class ScalarProjActivation(nn.Module):
    def __init__(self, a=4, b=1):  # a=2, b=-3
        super(ScalarProjActivation, self).__init__()
        self.a = a
        self.b = b

    def forward(self, cossim, x):
        """
        This sigmoid curve is inverted, so high positive values saturate at 0, and
        values <=0 saturate at 1. X values are the norm of the rejection vectors, therefore, the closer to 0
        the highest the score. The sigmoid shape can be seen across x, but its scale is dependent on cossim
        """
        # +1 --> shift cossim to positive values only, to not have negative activation outputs
        return ((cossim+1) / 2) / (1 + torch.exp(self.a * (cossim+1) * (x - self.b)))


class MLP_ScalarProj(nn.Module):
    def __init__(
        self,
        mlp_hidden,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
        criterion=True,
        a=4,
        b=1,
    ) -> None:
        super().__init__()

        self.encoder = nn.Linear(mlp_in, mlp_hidden)
        self.classifier = nn.Parameter(
            torch.randn((1, n_classes, mlp_hidden)), requires_grad=True
        )
        self.reset_outrepresentation()
        if criterion:
            self.act = ScalarProjActivation(a=a, b=b)
            self.criterion = nn.BCELoss(reduction="none")
            self.metrics_classif = MetricHandlerSIGMOID()

        if weight_init != "skip":
            self.apply(self._init_weights)
        else:
            print("Random Normalization")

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
        x = self.encoder(x.flatten(1))
        self.save_outrepresentation(x)
        rejection_vectors = (x.unsqueeze(1) - self.classifier) / np.sqrt(
            x.shape[-1]
        )  # euclidean distance normalized
        rej_norms = rejection_vectors.norm(2, dim=-1)
        return rej_norms
    
    def get_proba(self, logits):
        #with torch.no_grad():
        cossim = (
            torch.matmul(self.get_outrepresentation(), self.classifier[0].T)
            / self.classifier.shape[-1]
        )  # ~cossim between input representation and class vectors
        cossim = torch.clip(cossim, max=1, min=-1) # truncate, because this will give values not between 0 and 1 when fed to the activation
            # which with raise an error in the loss    
        logits = self.act(
            cossim, logits
        )
        return logits, cossim  

    def compute_loss(self, logits, targets):
        logits, _ = self.get_proba(logits)
        loss = self.criterion(logits, targets.float()).sum(-1).mean()
        self.metrics_classif.update_metrics(logits, targets, loss)
        return loss

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m




class ViT_body(nn.Module):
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
        # weight_init: 'skip', 'jax', 'jax_nlhb', 'moco', ''
        if weight_init != "skip":
            self.init_weights(weight_init)
        else:
            print("Random Initialization")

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
        return x


class Vit_Norm(nn.Module): #L2Norm_head
    def __init__(
        self,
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
        weight_init,
        n_classes=10,
        criterion=True,
        a=5,
        b=1.5,
    ) -> None:
        super().__init__()

        self.encoder = ViT_body(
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
            n_classes,
            weight_init,
        )
        self.classifier = nn.Parameter(
            torch.randn((1, n_classes, d_model)), requires_grad=True
        )

        self.reset_outrepresentation()
        if criterion:
            self.act = CustomSigmoid(a=a, b=b)
            self.criterion = nn.BCELoss(reduction="none")
            self.metrics_classif = MetricHandlerSIGMOID()

    #     if weight_init != "skip":
    #         self.apply(self._init_weights)
    #     else:
    #         print("Random Initialization")

    # def _init_weights(self, module):
    #     if isinstance(module, nn.Linear):
    #         nn.init.xavier_uniform_(module.weight)
    #         if module.bias is not None:
    #             nn.init.zeros_(module.bias)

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
        sig_logits = self.act(logits)
        loss = self.criterion(sig_logits, targets.float()) #+ (1 / 3) * logits
        loss = loss.sum(-1).mean()
        self.metrics_classif.update_metrics(sig_logits, targets, loss)
        return loss
    
    def get_proba(self, logits):
        return self.act(logits) 

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m


class CNN_body(nn.Module):
    def __init__(
        self,
        conv1=(32, 3, 1),
        conv2=(64, 3, 1),
        in_channels=1,
        fc1_in=9216,
        d_model=128,
        dropout=True,
        silu=True,
    ):
        super(CNN_body, self).__init__()
        self.conv1 = nn.Conv2d(
            in_channels, conv1[0], conv1[1], conv1[2]
        )  # in_channels, out_channels, kernel_size, stride
        self.conv2 = nn.Conv2d(conv1[0], conv2[0], conv2[1], conv2[2])
        self.max_pool = nn.MaxPool2d(2, stride=None)
        self.act = nn.SiLU() if silu else nn.ReLU()
        self.dropout1 = nn.Dropout(0.25) if dropout else nn.Identity()
        self.dropout2 = nn.Dropout(0.5) if dropout else nn.Identity()
        self.fc1 = nn.Linear(fc1_in, d_model)

    def forward(self, x):
        x = self.act(self.conv1(x))
        x = self.act(self.conv2(x))
        x = self.max_pool(x)
        x = self.dropout1(x)
        x = torch.flatten(x, 1)
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout2(x)  # don't really like it, but I'll allow it
        return x
    
class CNN_Norm(nn.Module): #L2Norm_head
    def __init__(
        self,
        conv1=(32, 3, 1),
        conv2=(64, 3, 1),
        in_channels=1,
        fc1_in=9216,
        d_model=128, #fc1_out
        dropout=True,
        silu=True,
        n_classes=10,
        criterion=True,
        a=5,
        b=1,
    ) -> None:
        super().__init__()

        self.encoder = CNN_body(
            conv1,
            conv2,
            in_channels,
            fc1_in,
            d_model, #fc1_out
            dropout,
            silu,
        )
        self.classifier = nn.Parameter(
            torch.randn((1, n_classes, d_model)), requires_grad=True
        )

        self.reset_outrepresentation()
        if criterion:
            self.act = CustomSigmoid(a=a, b=b)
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
        sig_logits = self.act(logits)
        loss = self.criterion(sig_logits, targets.float()) + (1 / 3) * logits
        loss = loss.sum(-1).mean()
        self.metrics_classif.update_metrics(sig_logits, targets, loss)
        return loss
    
    def get_proba(self, logits):
        return self.act(logits) 

    def reset_metrics(self):
        self.metrics_classif.reset_metrics()

    def get_metrics(self):
        m = self.metrics_classif.get_metrics()
        return m

"""
class MLP(nn.Module):
    def __init__(
        self,
        mlp_hidden,
        mlp_in=784,
        n_classes=10,
        weight_init="skip",
        criterion=True,
        no_softmax=False,
        compute_projections=False,
        normalize=False,
    ) -> None:
        super().__init__()

        self.encoder = nn.Linear(mlp_in, mlp_hidden)
        self.classifier = nn.Linear(mlp_hidden, n_classes)
        self.no_softmax = no_softmax
        self.compute_projs = compute_projections if no_softmax else False
        self.normalize = normalize if no_softmax and not compute_projections else False #normalize dot product
        self.reset_outrepresentation()
        if criterion:
            if no_softmax:
                self.prob_act = nn.Sigmoid() if not compute_projections else nn.GELU()
                self.criterion = nn.MSELoss(reduction="none")
                self.metrics_classif = MetricHandlerSIGMOID()
            else:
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

    def save_outrepresentation(self, x):
        self.rep = x #img out vector before dot product w/ each class vector is computed
    
    def reset_outrepresentation(self):
        self.rep = None
    
    def get_outrepresentation(self):
        return self.rep

    def forward(self, x):
        x = self.encoder(x.flatten(1))
        self.save_outrepresentation(x)
        if self.normalize: #normalized dot product --> This is not working. Precision and recall for positive class are always 0
            x = F.normalize(x, p=2, dim=-1)
            logits = self.classifier(x) #dot product of the data vector with each class vector
            with torch.no_grad():
                norms = self.classifier.weight.detach().norm(p=2, dim=-1)
            logits = logits / norms
            del norms
        else:
            logits = self.classifier(x) #dot product of the data vector with each class vector
        return logits

    def compute_loss(self, logits, targets):
        if self.no_softmax:
            if self.compute_projs: #compute projections
                #with torch.no_grad():
                #norms = self.classifier(self.classifier.weight).diag() # ||v||2 ** 2 for each class vector
                #norms = torch.matmul(self.classifier.weight, self.classifier.weight.T).diag()
                norms = self.classifier.weight.norm(p=2, dim=-1)**2
                scalar_proj_norm = (logits / norms) #.view(-1,1) * self.classifier.weight # (uv/vv)v
                # this is the scalar proj normalized by the norm of the class vector
                #scalar proj is unbounded
                #scalar_proj = self.prob_act(scalar_proj)
                scalar_proj = gaussian_activation(scalar_proj_norm, b=1)

                distance = self.criterion(scalar_proj, targets.float())
                #penalization = (scalar_proj**2).flatten().sum() #~L2 regularization for vector x
                loss = distance.sum(-1).mean() #+ 0.001*penalization
                #penalizing sclar projections > 1 (force the model to learn not produce x with too high lengths)
                # maybe I should directly optimize for the norm of x instead?
            else:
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


"""
