import torch
from torch.optim.lr_scheduler import StepLR
from torch.nn.utils import clip_grad_value_

import matplotlib.pyplot as plt
import os
import numpy as np
import time
import logging

plt.style.use('ggplot')

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



class SaveBestModel:
    """
    Class to save the best model while training. If the current epoch's 
    validation loss is less than the previous least less, then save the
    model state.

    https://debuggercafe.com/saving-and-loading-the-best-model-in-pytorch/
    """
    def __init__(
        self, debug=True, best_valid_loss=float('inf')
    ):
        self.debug = debug
        self.best_valid_loss = best_valid_loss
        self.checkpoint_metric = None

    def define_checkpoint_metric(self, checkpoint_metric):
        self.checkpoint_metric = checkpoint_metric
        
    def __call__(
        self, current_valid_loss, 
        epoch, model, optimizer, #criterion,
        path
    ):

        os.makedirs(path, exist_ok=True)

        if self.debug is True and epoch % 10 == 0 and epoch != 0:
            #save weights in intervals of 10 epochs

            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                #'loss': criterion,
                }, path + f'epoch{epoch}.pth')


        if current_valid_loss < self.best_valid_loss:
            self.best_valid_loss = current_valid_loss
            #print(f"\nBest validation loss: {self.best_valid_loss}")
            print(f"Saving best model for epoch: {epoch}, Best {self.checkpoint_metric}: {self.best_valid_loss}\n")
            
            torch.save({
                'epoch': epoch,
                'model_state_dict': model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                #'loss': criterion,
                }, path+'best_model.pth'
            )


class EarlyStopping:
    def __init__(self, patience=7, min_delta=0):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 7
            min_delta (float): Minimum change in the monitored quantity to qualify as an improvement.
                                Default: 0
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False

    def __call__(self, loss):
        score = loss

        if self.best_score is None:
            self.best_score = score
        elif score + self.min_delta >= self.best_score: #if loss does not improve
            # it's considered an improvement, only if the loss us lower than the 
            # previous best score by a margin of min_delta
            self.counter += 1
            print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0




class Training:
    def __init__(self, model, model_name, optimizer,
                 scheduler=False, step_size=30, gamma=0.1, base_path=os.getcwd(), debug=True):
        self.model = model
        self.history = {}
        self.optimizer = optimizer #if this is not defined (None), the train funtction will use the NoAmOpt class
        if optimizer is None:
            self.schedulerLR = None
            print("NOAMP does not need scheduler for LR!!!")
        else:
            self.schedulerLR = StepLR(optimizer, step_size=step_size, gamma=gamma) if scheduler else None
        self.earlystopper = EarlyStopping(patience=15, min_delta=0)
        self.NoAmp = True if optimizer is None else False
        self.model_name = model_name
        self.clip = False
        if "rnn" in model_name or "gru" in model_name:
            self.clip = True
        #self.initialize = initialize
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        self.saver = SaveBestModel(debug=debug)

    def print_parameters(self):
        # total parameters and trainable parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"{total_params:,} total parameters.")
        total_trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"{total_trainable_params:,} training parameters.\n")

    def check_grads(self):
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                print(name, parameter.grad.norm().item())


    def get_std_opt(self, d_model, factor, training_steps, warmup_rate, lr=0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0):
        #training_steps = n_epohs* n_batches
        return NoamOpt(d_model, factor, warmup_rate*training_steps,
                torch.optim.Adam(self.model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))

    def save_model(self, epoch):
        """
        Function to save the trained model to disk.
        """
        print(f"Saving final model...")
        path = self.base_path + '/{}/weights/'.format(self.model_name)
        if self.NoAmp:
            optimizer = self.optimizer.optimizer
        else:
            optimizer = self.optimizer
        os.makedirs(path, exist_ok=True)
        torch.save({
                    'epoch': epoch,
                    'model_state_dict': self.model.state_dict(),
                    'optimizer_state_dict': optimizer.state_dict(),
                    #'loss': self.criterion,
                    }, path+'final_model.pth')

    def save_plots(self):
        """
        Function to save the loss and accuracy plots to disk.
        """
        path = self.base_path + '/{}/plots/'.format(self.model_name)
        os.makedirs(path, exist_ok=True)

        metrics = np.array([k.split("_")[1] for k in self.history.keys()])

        for metric in np.unique(metrics):
            # metric plots
            plt.figure(figsize=(10, 7))
            for k in self.history.keys():
                if metric in k:
                    plt.plot(
                        self.history[k], linestyle='-', 
                        label=k
                    )

            plt.xlabel('Epochs')
            plt.ylabel(metric)
            plt.legend()
            plt.savefig(path+metric+'.png')
            plt.close()


    def train(self, epochs, train_loader, valid_loader=None, checkpoint_metric='val_TLoss',
              d_model=768, factor=2, warmup_rate=0.3, lr=0, betas=(0.9, 0.99), eps=1e-9, 
              weight_decay=0.0, save_plots=True):
        self.saver.define_checkpoint_metric(checkpoint_metric)
        logger = logging.getLogger("") 
        torch.cuda.empty_cache()

        nb_batches_train = len(train_loader)
        if self.optimizer == None:
            print("NoAmp optimizer being initialized!")
            self.NoAmp = True
            training_steps = epochs * nb_batches_train
            self.optimizer = self.get_std_opt(d_model, factor, training_steps, warmup_rate,
                                        lr=lr, betas=betas, eps=eps, weight_decay=weight_decay)

        for epoch in range(epochs):
            tini = time.time()
            train_iterator = iter(train_loader)
            #train_acc = 0
            self.model.train()

            for batch in train_iterator:
                x = batch[0].to(device)
                token_type_ids = batch[1].to(device) 
                attention_mask = batch[2].to(device) #padding mask
                y_rel = batch[-1][0].to(device)
                y_tail = batch[-1][1].to(device)
                
                #print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x, token_type_ids, attention_mask)  # ①
                loss = self.model.compute_loss(outs, y_rel, y_tail, w=100)
                
                self.model.zero_grad()  # ③ ==optimizer.zero_grad() if the model.parameters() are all inside that optimizer
                loss.backward()  # ④
                if self.clip:
                    clip_grad_value_(self.model.parameters(), 2)
                self.optimizer.step()  # ⑤

                del outs, x, y_rel, y_tail, loss
            
            tout = time.time()
            train_metrics_dict = self.model.get_metrics() #metrics for each batch of this epoch
            self.model.reset_metrics()

            for k, v in train_metrics_dict.items():
                if 'train_' + k not in self.history.keys():
                    self.history['train_' + k] = []
                self.history['train_' + k].append(torch.tensor(v).mean().item())
                if "Loss" in k:
                    epoch_train_loss = self.history['train_' + k][-1]

            if valid_loader is not None:
                #print('Evaluating on validation:')
                self.evaluate(valid_loader)

            # PRINTING RESULTS
            ex = 'Epoch {}: '.format(epoch)
            for k,v in self.history.items():
                ex += '{}={:6.4f}, '.format(k, v[-1])

            #print(ex)
            logger.info(ex)
            #print(f"\n Train time for Epoch {epoch}: {tout - tini}s")
            logger.info(f"\n Train time for Epoch {epoch}: {tout - tini}s")

            del train_metrics_dict

            if self.NoAmp:
                self.saver(
                    self.history[checkpoint_metric][-1], epoch, 
                    self.model, self.optimizer.optimizer,
                    path = self.base_path+'/{}/weights/'.format(self.model_name)
                )
            else:
                self.saver(
                    self.history[checkpoint_metric][-1], epoch, 
                    self.model, self.optimizer,
                    path = self.base_path+'/{}/weights/'.format(self.model_name)
                )
            
            self.earlystopper(epoch_train_loss)
            if self.earlystopper.early_stop:
                logger.info("Early stopping triggered")
                # save the trained model weights for a final time
                break
            elif self.schedulerLR is not None:
                self.schedulerLR.step()

        # save the trained model weights for a final time
        self.save_model(epoch)
        if save_plots:
            self.save_plots()
        



    def evaluate(self, data_loader):
        data_iterator = iter(data_loader)
        self.model.eval()
        with torch.no_grad():
            for batch in data_iterator:
                x = batch[0].to(device)
                token_type_ids = batch[1].to(device) 
                attention_mask = batch[2].to(device) #padding mask
                y_rel = batch[-1][0].to(device)
                y_tail = batch[-1][1].to(device)
                
                #print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x, token_type_ids, attention_mask)  # ①
                loss = self.model.compute_loss(outs, y_rel, y_tail, w=100)

                del outs, x, y_rel, y_tail, loss
            
            val_metrics_dict = self.model.get_metrics()
            self.model.reset_metrics()

            for k, v in val_metrics_dict.items():
                if 'val_' + k not in self.history.keys():
                    self.history['val_' + k] = []
                self.history['val_' + k].append(torch.tensor(v).mean().item())
            
            del val_metrics_dict


    def test(self, data_loader, load_weights_path=None):
        if load_weights_path is not None:
            print('Loading pre-trained model weights...')
            state_dict = torch.load(load_weights_path)
            self.model.load_state_dict(state_dict['model_state_dict'])
        data_iterator = iter(data_loader)
        nb_batches = len(data_loader)
        self.model.eval()
        acc_total = 0 
        preds, targets, preds_prob = [], [], []
        logger = logging.getLogger("") 

        with torch.no_grad():
            for idx, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                token_type_ids = batch[1].to(device) 
                attention_mask = batch[2].to(device) #padding mask
                y_rel = batch[-1][0].to(device)
                y_tail = batch[-1][1].to(device)
                
                #print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x, token_type_ids, attention_mask)  # ①
                del x, y_rel
            
                probs = torch.nn.functional.softmax(outs, dim=-1)
                batch_preds_prob, batch_preds = probs.max(1)
                acc = (batch_preds == y_tail).cpu().numpy().mean()
                print(f"Batch {idx}: {acc * 100}% of accuracy; Mean pred prob: {batch_preds_prob.mean().item()}")
                logger.info(f"Batch {idx}: {acc * 100}% of accuracy; Mean pred prob: {batch_preds_prob.mean().item()}")
                acc_total += acc
                preds.append(batch_preds.cpu().numpy())
                targets.append(y_tail.cpu().numpy())
                preds_prob.append(batch_preds_prob.cpu().numpy())
                del batch_preds, outs, y_tail, acc

        print(f"Accuracy: {(acc_total / nb_batches) * 100}")
        logger.info(f"Accuracy: {(acc_total / nb_batches) * 100}")
        return targets, preds, preds_prob



class NoamOpt:
    "Optim wrapper that implements rate."
    def __init__(self, model_size, factor, warmup, optimizer):
        self.optimizer = optimizer
        self._step = 0
        self.warmup = warmup
        self.factor = factor
        self.model_size = model_size
        self._rate = 0
        
    def step(self):
        "Update parameters and rate"
        self._step += 1
        rate = self.rate()
        for p in self.optimizer.param_groups:
            p['lr'] = rate
        self._rate = rate
        self.optimizer.step()
        
    def rate(self, step = None):
        "Implement `lrate` above"
        if step is None:
            step = self._step
        return self.factor * \
            (self.model_size ** (-0.5) *
            min(step ** (-0.5), step * self.warmup ** (-1.5)))



def get_std_opt(model, factor, training_steps, lr=0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0):
    #training_steps = n_epohs* n_batches
    return NoamOpt(model.encoder.d_model, factor, 0.3*training_steps,
            torch.optim.Adam(model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay))
