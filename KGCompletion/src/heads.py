import torch 
from torch import nn
from torchmetrics.classification import MulticlassF1Score as F1Score
from sklearn.metrics import f1_score

import numpy as np

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class RELClassifier(nn.Module):
    def __init__(self, d_model, n_classes):
        super().__init__()
        
        self.classifier = nn.Linear(d_model, n_classes)
        self.criterion = torch.nn.CrossEntropyLoss(reduction='mean') #her, as long as the batch size is always the same, the number
        # of entities entering the loss is the same

        self.metrics = {"CLoss": [], "CAcc": [], "CF1": []}
        #self.F1 = F1Score(num_classes = n_classes).to(device)

    # def _init_head(self, head_bias=0): #init_weights_vit_jax in pytorch github = VIT_Jax Github
    #     for module in self.regressor:
    #         if isinstance(module, nn.Linear):
    #             nn.init.zeros_(module.weight)
    #             nn.init.constant_(module.bias, head_bias)

                
    def forward(self, rel_embbeding):
        out = self.classifier(rel_embbeding)
        return out
    
    def compute_loss(self, out, y): 
        '''
        y tensor (batch_size, 1): id of the relation class for each sequence        
        '''
        loss = self.criterion(out, y)
        self.update_metrics(out, y, loss)
        return loss

    def update_metrics(self, out_eval, y_eval, loss):
        preds = out_eval.argmax(1)
        self.metrics["CAcc"].append( (preds == y_eval).cpu().numpy().mean() )
        if np.isnan( self.metrics["CAcc"][-1]):
            print(preds)
        #self.metrics["CF1"].append( self.F1(preds, y_eval).mean() )
        #self.metrics["TF1"].append( self.F1(preds, y_eval).mean() )
        f1_metric = f1_score(preds.cpu().numpy(), y_eval.cpu().numpy(), average='micro')
        #micro: avregares TP and FP globally
        self.metrics["CF1"].append(f1_metric)
        self.metrics["CLoss"].append( loss )

    def reset_metrics(self):
        self.metrics = {"CLoss": [], "CAcc": [], "CF1": []}

    def get_metrics(self):
        return self.metrics


class TAILClassifier(nn.Module):
    def __init__(self, d_model, n_classes):
        super().__init__()
        
        self.classifier = nn.Linear(d_model, n_classes) # tail de-emdeddings: model should learn the d_model vectors for each tail class
        self.criterion = torch.nn.CrossEntropyLoss(reduction='mean') #her, as long as the batch size is always the same, the number
        # of entities entering the loss is the same

        self.metrics = {"TLoss": [], "TAcc": [], "TF1": []}
        #self.F1 = F1Score(num_classes = n_classes).to(device)

    # def _init_head(self, head_bias=0): #init_weights_vit_jax in pytorch github = VIT_Jax Github
    #     for module in self.regressor:
    #         if isinstance(module, nn.Linear):
    #             nn.init.zeros_(module.weight)
    #             nn.init.constant_(module.bias, head_bias)

                
    def forward(self, pred_tail_embedding):
        out = self.classifier(pred_tail_embedding)
        return out
    
    def compute_loss(self, out, y): 
        '''
        y tensor (batch_size, 1): id of the relation class for each sequence        
        '''
        loss = self.criterion(out, y)
        self.update_metrics(out, y, loss)
        return loss

    def update_metrics(self, out_eval, y_eval, loss):
        preds = out_eval.argmax(1)
        self.metrics["TAcc"].append( (preds == y_eval).cpu().numpy().mean() )
        if np.isnan( self.metrics["TAcc"][-1]):
            print(preds)
        #self.metrics["TF1"].append( self.F1(preds, y_eval).mean() )
        f1_metric = f1_score(y_eval.cpu().numpy(), preds.cpu().numpy(), average='micro')
        #micro: avregares TP and FP globally
        self.metrics["TF1"].append(f1_metric)
        self.metrics["TLoss"].append( loss )

    def reset_metrics(self):
        self.metrics = {"TLoss": [], "TAcc": [], "TF1": []}

    def get_metrics(self):
        return self.metrics







class CLSClassifier(nn.Module):
    def __init__(self, d_model, n_classes):
        super().__init__()
        
        self.classifier = nn.Linear(d_model, n_classes)
        self.criterion = torch.nn.CrossEntropyLoss(reduction='mean') #her, as long as the batch size is always the same, the number
        # of entities entering the loss is the same

        self.metrics = {"CLoss": [], "CAcc": [], "CF1": []}
        self.F1 = F1Score(num_classes = n_classes).to(device)

    # def _init_head(self, head_bias=0): #init_weights_vit_jax in pytorch github = VIT_Jax Github
    #     for module in self.regressor:
    #         if isinstance(module, nn.Linear):
    #             nn.init.zeros_(module.weight)
    #             nn.init.constant_(module.bias, head_bias)

                
    def forward(self, x):
        out = self.classifier(x[:, 0, :]) #CLS token is teh first in each sequence
        return out
    
    def compute_loss(self, out, y): 
        '''
        y tensor (batch_size, 1): id of the relation class for each sequence        
        '''
        loss = self.criterion(out, y)
        self.update_metrics(out, y, loss)
        return loss

    def update_metrics(self, out_eval, y_eval, loss):
        preds = out_eval.argmax(1)
        self.metrics["CAcc"].append( (preds == y_eval).cpu().numpy().mean() )
        if np.isnan( self.metrics["CAcc"][-1]):
            print(preds)
        self.metrics["CF1"].append( self.F1(preds, y_eval).mean() )
        self.metrics["CLoss"].append( loss )

    def reset_metrics(self):
        self.metrics = {"CLoss": [], "CAcc": [], "CF1": []}

    def get_metrics(self):
        return self.metrics


class TokenClassifier(nn.Module):
    def __init__(self, d_model, vocab_size):
        super().__init__()

        self.de_embeddings = nn.Linear(d_model, vocab_size - 1) #Remove MASK token as class
        self.criterion = torch.nn.CrossEntropyLoss(reduction='none')

        self.metrics = {"TLoss": [], "TAcc": [], "TF1": []}
        self.F1 = F1Score(num_classes = vocab_size - 1).to(device)

    def forward(self, x):
        out = self.de_embeddings(x[:, 1:, :]) #don't include CLS token
        return out
    
    def compute_loss(self, out, y):
        batch_size, seq_len, vocabulary_size = out.size()
        logits_flat = out.view(batch_size * seq_len, vocabulary_size)
        targets_flat = y.view(batch_size * seq_len)

        y_mask = torch.where((targets_flat != 0)) #we only optimize on the masked tokens
        out_eval = logits_flat[y_mask]
        y_eval = targets_flat[y_mask]

        loss = self.criterion(out_eval, y_eval.long())
        loss = loss.mean()
        self.update_metrics(out_eval, y_eval.long(), loss)
        return loss
                
    
    def update_metrics(self, out_eval, y_eval, loss):
        preds = out_eval.argmax(1)
        self.metrics["TAcc"].append( (preds == y_eval).cpu().numpy().mean() )
        if np.isnan( self.metrics["TAcc"][-1]):
            print(preds)
        self.metrics["TF1"].append( self.F1(preds, y_eval).mean() )
        #f1_metric = f1_score(preds.cpu().numpy(), y_eval.cpu().numpy(), average='micro')
        #self.metrics["TF1"].append(f1_metric)
        self.metrics["TLoss"].append( loss )

    def reset_metrics(self):
        self.metrics = {"TLoss": [], "TAcc": [], "TF1": []}

    def get_metrics(self):
        return self.metrics
