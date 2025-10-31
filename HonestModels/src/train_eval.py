import torch
from torch.optim.lr_scheduler import StepLR
from torch.nn.utils import clip_grad_value_

import matplotlib.pyplot as plt
import os
import numpy as np
import time
import logging

plt.style.use("ggplot")

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class SaveBestModel:
    """
    Class to save the best model while training. If the current epoch's
    validation loss is less than the previous least less, then save the
    model state.

    https://debuggercafe.com/saving-and-loading-the-best-model-in-pytorch/
    """

    def __init__(self, epoch_freq=10, debug=True, best_valid_loss=float("inf")):
        self.debug = debug
        self.epoch_freq = epoch_freq
        self.best_valid_loss = best_valid_loss
        self.checkpoint_metric = None

    def define_checkpoint_metric(self, checkpoint_metric):
        self.checkpoint_metric = checkpoint_metric

    def __call__(self, current_valid_loss, epoch, model, optimizer, path):  # criterion,

        os.makedirs(path, exist_ok=True)

        if self.debug is True and epoch % self.epoch_freq == 0:  # and epoch != 0:
            # save weights in intervals of 10 epochs

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': criterion,
                },
                path + f"epoch{epoch}.pth",
            )

        if current_valid_loss < self.best_valid_loss:
            self.best_valid_loss = current_valid_loss
            # print(f"\nBest validation loss: {self.best_valid_loss}")
            print(
                f"Saving best model for epoch: {epoch}, Best {self.checkpoint_metric}: {self.best_valid_loss}\n"
            )

            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': criterion,
                },
                path + "best_model.pth",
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
        elif score + self.min_delta >= self.best_score:  # if loss does not improve
            # it's considered an improvement, only if the loss us lower than the
            # previous best score by a margin of min_delta
            self.counter += 1
            print(f"EarlyStopping counter: {self.counter} out of {self.patience}")
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


class Training:
    def __init__(
        self,
        model,
        model_name,
        optimizer,
        epoch_freq=10,  # ferquency to save weights
        patience=20,  # for early stopper
        min_delta=0,
        scheduler=False,
        step_size=30,
        gamma=0.1,
        base_path=os.getcwd(),
        debug=True,
    ):
        self.model = model
        self.history = {}
        self.optimizer = optimizer  # if this is not defined (None), the train funtction will use the NoAmOpt class
        if optimizer is None:
            self.schedulerLR = None
            print("NOAMP does not need scheduler for LR!!!")
        else:
            self.schedulerLR = (
                StepLR(optimizer, step_size=step_size, gamma=gamma)
                if scheduler
                else None
            )

        self.earlystopper = EarlyStopping(patience=patience, min_delta=min_delta)
        self.NoAmp = True if optimizer is None else False
        self.model_name = model_name
        self.clip = True #False
        self.base_path = base_path
        os.makedirs(base_path, exist_ok=True)
        self.saver = SaveBestModel(epoch_freq=epoch_freq, debug=debug)

    def print_parameters(self):
        # total parameters and trainable parameters
        total_params = sum(p.numel() for p in self.model.parameters())
        print(f"{total_params:,} total parameters.")
        total_trainable_params = sum(
            p.numel() for p in self.model.parameters() if p.requires_grad
        )
        print(f"{total_trainable_params:,} training parameters.\n")

    def check_grads(self):
        for name, parameter in self.model.named_parameters():
            if parameter.grad is not None:
                # if name not in self.grad_dict.keys():
                #     self.grad_dict[name] = []
                print(name, parameter.grad.norm().item())
                # self.grad_dict[name].append(parameter.grad.norm().item())

    def get_std_opt(
        self,
        d_model,
        factor,
        training_steps,
        warmup_rate,
        lr=0,
        betas=(0.9, 0.98),
        eps=1e-9,
        weight_decay=0.0,
    ):
        # training_steps = n_epohs* n_batches
        return NoamOpt(
            d_model,
            factor,
            warmup_rate * training_steps,
            torch.optim.Adam(
                self.model.parameters(),
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            ),
        )

    def save_model(self, epoch, batch=None, name="final_model"):
        """
        Function to save the trained model to disk.
        """
        print(f"Saving final model...")
        path = self.base_path + "/{}/weights/".format(self.model_name)
        if self.NoAmp:
            optimizer = self.optimizer.optimizer
        else:
            optimizer = self.optimizer
        os.makedirs(path, exist_ok=True)
        if batch is None:
            torch.save(
                {
                    "epoch": epoch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': self.criterion,
                },
                path + f"{name}.pth",
            )
        else:
            torch.save(
                {
                    "epoch": epoch,
                    "batch": batch,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    #'loss': self.criterion,
                },
                path + f"{name}.pth",
            )

    def save_plots(self):
        """
        Function to save the loss and accuracy plots to disk.
        """
        path = self.base_path + "/{}/plots/".format(self.model_name)
        os.makedirs(path, exist_ok=True)

        metrics = np.array([k.split("_")[1] for k in self.history.keys()])

        for metric in np.unique(metrics):
            # metric plots
            plt.figure(figsize=(10, 7))
            for k in self.history.keys():
                if metric in k:
                    plt.plot(self.history[k], linestyle="-", label=k)

            plt.xlabel("Epochs")
            plt.ylabel(metric)
            plt.legend()
            plt.savefig(path + metric + ".png")
            plt.close()

    def train(
        self,
        epochs,
        train_loader,
        valid_loader=None,
        checkpoint_metric="val_TLoss",
        d_model=768,
        factor=2,
        warmup_rate=0.3,
        lr=0,
        betas=(0.9, 0.99),
        eps=1e-9,
        weight_decay=0.0,
        zoom_in=False,  # save model weight and train metrics for batchs in epoch 0 as well
        save_plots=True,
    ):
        self.saver.define_checkpoint_metric(checkpoint_metric)
        logger = logging.getLogger("")
        torch.cuda.empty_cache()

        nb_batches_train = len(train_loader)
        if self.optimizer == None:
            print("NoAmp optimizer being initialized!")
            self.NoAmp = True
            training_steps = epochs * nb_batches_train
            self.optimizer = self.get_std_opt(
                d_model,
                factor,
                training_steps,
                warmup_rate,
                lr=lr,
                betas=betas,
                eps=eps,
                weight_decay=weight_decay,
            )

        for epoch in range(epochs):
            tini = time.time()
            train_iterator = iter(train_loader)
            # train_acc = 0
            self.model.train()

            for b, batch in enumerate(train_iterator):
                x = batch[0].to(device)
                y = batch[1].to(device)
        
                # print(y.max().item(), y.min().item())
                # print(x.dtype, y.dtype)
                # print(x.shape, y.shape)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                loss = self.model.compute_loss(outs, y)

                self.model.zero_grad()  # ③ ==optimizer.zero_grad() if the model.parameters() are all inside that optimizer
                loss.backward()  # ④
                # self.check_grads()
                if self.clip:
                    clip_grad_value_(self.model.parameters(), 1)
                self.optimizer.step()  # ⑤

                if epoch == 0 and zoom_in and b < 40:
                    self.save_model(epoch, b, name=f"epoch0_b{b}")
                    batch_metrics_dict = self.model.get_metrics()
                    ex = "Batch {}- Epoch {}: ".format(b, epoch)
                    for k, v in batch_metrics_dict.items():
                        if "Loss" in k:
                            ex += "{}={:6.4f}, ".format(k, v[-1].item())
                        else:
                            ex += "{}={:6.4f}, ".format(k, v[-1])
                    logger.info(ex)

                del outs, x, y, loss

            tout = time.time()
            train_metrics_dict = (
                self.model.get_metrics()
            )  # metrics for each batch of this epoch
            self.model.reset_metrics()

            for k, v in train_metrics_dict.items():
                if "train_" + k not in self.history.keys():
                    self.history["train_" + k] = []
                self.history["train_" + k].append(torch.tensor(v).mean().item())
                if "Loss" in k:
                    epoch_train_loss = self.history["train_" + k][-1]

            if valid_loader is not None:
                # print('Evaluating on validation:')
                self.evaluate(valid_loader)

            # PRINTING RESULTS
            ex = "Epoch {}: ".format(epoch)
            for k, v in self.history.items():
                ex += "{}={:6.4f}, ".format(k, v[-1])
            logger.info(ex)
            logger.info(f"\n Train time for Epoch {epoch}: {tout - tini}s")

            del train_metrics_dict

            if self.NoAmp:
                self.saver(
                    self.history[checkpoint_metric][-1],
                    epoch,
                    self.model,
                    self.optimizer.optimizer,
                    path=self.base_path + "/{}/weights/".format(self.model_name),
                )
            else:
                self.saver(
                    self.history[checkpoint_metric][-1],
                    epoch,
                    self.model,
                    self.optimizer,
                    path=self.base_path + "/{}/weights/".format(self.model_name),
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
                y = batch[1].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                loss = self.model.compute_loss(outs, y)

                del outs, x, y, loss

            val_metrics_dict = self.model.get_metrics()
            self.model.reset_metrics()

            for k, v in val_metrics_dict.items():
                if "val_" + k not in self.history.keys():
                    self.history["val_" + k] = []
                self.history["val_" + k].append(torch.tensor(v).mean().item())

            del val_metrics_dict

    def test(
        self,
        data_loader,
        load_weights_path=None,
        save_all_probs=False,
    ):
        if load_weights_path is not None:
            print("Loading pre-trained model weights...")
            state_dict = torch.load(load_weights_path)
            self.model.load_state_dict(state_dict["model_state_dict"])
        data_iterator = iter(data_loader)
        nb_batches = len(data_loader)
        self.model.eval()
        acc_total = 0
        n_correct = 0
        preds, targets, preds_prob, all_probs = [], [], [], []
        logger = logging.getLogger("")

        with torch.no_grad():
            for idx, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                y = batch[1].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                del x

                probs = self.model.get_proba(outs)
                predictions = (probs > 0.5).float().squeeze(0)
                batch_targs = y.argmax(1)
                batch_preds_prob, batch_preds = probs.max(
                    1
                )  # writing the mean of max probs to log
                # batch_preds here will be the first index == 1, even if there's more than one
                ixs_multipreds = [
                    i
                    for i, inp in enumerate(probs)
                    if torch.count_nonzero(inp == inp.max()).item() > 1
                ]
                if len(ixs_multipreds) >= 1:
                    logger.info(
                        f"Predicted more than 1 class w/ max prob for ixs: {ixs_multipreds}, target classes: {batch_targs[ixs_multipreds].cpu().detach().numpy()}"
                    )
                acc = (batch_preds == batch_targs).cpu().numpy().mean()
                n_correct += (batch_preds == batch_targs).sum().item()
                # print(
                #    f"Batch {idx}: {acc * 100}% of accuracy; Mean pred prob: {batch_preds_prob.mean().item()}"
                # )
                logger.info(
                    f"Batch {idx}: {acc * 100}% of accuracy; Mean pred prob: {batch_preds_prob.mean().item()}"
                )
                acc_total += acc
                preds.extend(batch_preds.cpu().numpy())
                targets.extend(batch_targs.cpu().numpy())
                preds_prob.extend(batch_preds_prob.cpu().numpy())
                if save_all_probs:
                    # all_probs = [str(list(batch.cpu().numpy())) for batch in probs]
                    all_probs.append(probs.cpu())
                del batch_preds, batch_targs, outs, y, acc

        # print(f"Accuracy: {(acc_total / nb_batches) * 100}")
        logger.info(f"Accuracy: {(acc_total / nb_batches) * 100}")
        logger.info(f"Number of correctly predicted samples: {n_correct}")
        if save_all_probs:
            return targets, preds, preds_prob, torch.cat(all_probs, axis=0)
        else:
            return targets, preds, preds_prob, None

    def inference(
        self,
        data_loader,
        load_weights_path=None,
        save_all_probs=False,
    ):
        """
        Same as test method, but no need for targets. No acc computation.
        """
        if load_weights_path is not None:
            print("Loading pre-trained model weights...")
            state_dict = torch.load(load_weights_path)
            self.model.load_state_dict(state_dict["model_state_dict"])
        data_iterator = iter(data_loader)
        self.model.eval()
        preds, preds_prob, all_probs = [], [], []
        logger = logging.getLogger("")

        with torch.no_grad():
            for idx, batch in enumerate(data_iterator):
                x = batch.to(device)
                outs = self.model(x)  # ①
                del x

                assert outs.shape[0] == 1, "Batch size needs to be 1"
                probs = self.model.get_proba(outs)
                predictions = (probs > 0.5).float().squeeze(0)
                batch_preds = torch.where(predictions == 1)[0]  # .float().mean()
                batch_preds_prob, _ = probs.max(
                    1
                )  # writing the mean of max probs to log
                logger.info(
                    f"Batch {idx}: Pred: {batch_preds.cpu().numpy()}; Mean pred prob: {batch_preds_prob.mean().item()}"
                )
                preds.append(np.asarray(batch_preds.cpu().numpy()))
                preds_prob.extend(batch_preds_prob.cpu().numpy())
                if save_all_probs:
                    all_probs.append(probs.cpu())
                del batch_preds, outs

        if save_all_probs:
            return preds, preds_prob, torch.cat(all_probs, axis=0)
        else:
            return preds, preds_prob, None

    def inference_stats(
        self,
        data_loader,
        load_weights_path=None,
        batch_size=1,
    ):

        if load_weights_path is not None:
            print("Loading pre-trained model weights...")
            state_dict = torch.load(load_weights_path)
            self.model.load_state_dict(state_dict["model_state_dict"])
        data_iterator = iter(data_loader)
        self.model.eval()
        logger = logging.getLogger("")
        self.model.eval()
        preds, probs_singlepred, probs_multipred = [], [], []
        ixs_Nopreds, ixs_multipred, ixs_normal = [], [], []
        ginis = {"Single": [], "Multi": [], "None": []}
        (
            max_multipred_logit,
            min_multipred_logit,
            max_none_logit,
            min_none_logit,
            max_onepred_logit,
            min_onepred_logit,
        ) = (-1000, 1000, -1000, 1000, -1000, 1000)

        with torch.no_grad():
            for idx, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                outs = self.model(x)  # ①
                del x

                probs = self.model.get_proba(outs)
                predictions = (probs > 0.5).float().squeeze(0)
                pred_classes = torch.where(predictions == 1)[0]
                gini_coeff = gini(probs.cpu().numpy())
                if pred_classes.size(0) > 1:  # multi preds
                    ixs_multipred.append(idx)
                    batch_preds = pred_classes.cpu().numpy()
                    if torch.any(outs[0, pred_classes] < min_multipred_logit):
                        min_multipred_logit = outs[0, pred_classes].min()
                    if torch.any(outs[0, pred_classes] > max_multipred_logit):
                        max_multipred_logit = outs[0, pred_classes].max()
                    probs_multipred.append(probs[0, pred_classes].cpu().numpy())
                    ginis["Multi"].append(gini_coeff)

                elif pred_classes.size(0) == 0:  # no preds
                    ixs_Nopreds.append(idx)
                    if outs.max() > max_none_logit:
                        max_none_logit = outs.max()
                    if outs.min() < min_none_logit:
                        min_none_logit = outs.min()
                    batch_preds = [None]
                    ginis["None"].append(gini_coeff)

                else:  # only 1 pred
                    ixs_normal.append(idx)
                    if outs[0, pred_classes] < min_onepred_logit:
                        min_onepred_logit = outs[0, pred_classes].item()
                    if outs[0, pred_classes] > max_onepred_logit:
                        max_onepred_logit = outs[0, pred_classes].item()
                    batch_preds = pred_classes.cpu().numpy()
                    probs_singlepred.append(probs[0, pred_classes].cpu().numpy())
                    ginis["Single"].append(gini_coeff)

                preds.append(batch_preds)
                del batch_preds, outs

        N = len(data_iterator) * batch_size
        logger.info(
            f"No of times the model predicted 1 class: {len(ixs_normal)/N}; multiple classes: {len(ixs_multipred)/N}; no class: {len(ixs_Nopreds)/N}"
        )
        logger.info(
            f"One Pred logits range: [{min_onepred_logit}, {max_onepred_logit}]\nMulti Preds logits range: [{min_multipred_logit}, {max_multipred_logit}]\nNone Preds logits range: [{min_none_logit}, {max_none_logit}]"
        )
        logger.info(
            f"Mean 'probability' of predicted classes when only one class was predicted: {np.asarray(probs_singlepred).mean()}\n"
        )
        for k, v in ginis.items():
            if len(v) > 0:
                gini_array = np.asarray(v)
                logger.info(
                    f"Gini coeff for {k} pred:\n[min,max]=[{gini_array.min(), gini_array.max()}];\n[mean-std, mean+std]={gini_array.mean()-gini_array.std()}, {gini_array.mean()+gini_array.std()}\n"
                )
        del gini_array, k, v
        return (
            preds,
            probs_singlepred,
            probs_multipred,
            ixs_Nopreds,
            ixs_multipred,
            ixs_normal,
            ginis,
        )

    def get_logits(
        self,
        data_loader,
        load_weights_path=None,
        ignore_classes=[1, 9],
        num_classes=10,
        gap=False,
    ):
        if load_weights_path is not None:
            print("Loading pre-trained model weights...")
            state_dict = torch.load(load_weights_path)
            self.model.load_state_dict(state_dict["model_state_dict"])
        data_iterator = iter(data_loader)
        self.model.eval()
        logits, targets = [], []

        if ignore_classes is not None:
            mask = torch.ones((1, num_classes), dtype=torch.bool)
            mask[0, ignore_classes] = False

        with torch.no_grad():
            for _, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                if not gap:
                    y = batch[1].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                del x
                if ignore_classes is not None:
                    logits.extend(outs[:, mask[0]].detach().cpu())
                    if not gap:
                        targets.extend(y[:, mask[0]].detach().cpu())
                    else:
                        targets.extend(
                            torch.zeros(outs[:, mask[0]].shape).detach().cpu()
                        )
                else:
                    logits.extend(outs.detach().cpu())
                    if not gap:
                        targets.extend(y.detach().cpu())
                    else:
                        targets.extend(torch.zeros(outs.shape).detach().cpu())
                del outs

        return torch.stack(logits).to(torch.float64), torch.stack(targets)

    def get_xrep(
        self,
        data_loader,
        load_weights_path=None,
        ignore_classes=[1, 9],
        num_classes=10,
        gap=False,
        get_classw=False,
    ):
        if load_weights_path is not None:
            print("Loading pre-trained model weights...")
            state_dict = torch.load(load_weights_path)
            self.model.load_state_dict(state_dict["model_state_dict"])
        data_iterator = iter(data_loader)
        self.model.eval()
        reps, targets = [], []

        mask = torch.ones((1, num_classes), dtype=torch.bool)
        if ignore_classes is not None:
            mask[0, ignore_classes] = False

        with torch.no_grad():
            for _, batch in enumerate(data_iterator):
                x = batch[0].to(device)
                if not gap:
                    y = batch[1].to(device)

                # print("LEARNING RATE: ", optimizer._rate)
                outs = self.model(x)  # ①
                rep = self.model.get_outrepresentation()
                del x

                reps.append(rep.squeeze(0).detach().cpu())
                if not gap:
                    targets.extend(y[:, mask[0]].detach().cpu())
                else:
                    targets.extend(torch.zeros(outs[:, mask[0]].shape).detach().cpu())
                del rep, outs

        if get_classw:
            return (
                torch.stack(reps).to(torch.float64),
                torch.stack(targets),
                self.model.classifier.weight.data[mask[0], :].to(torch.float64),
            )
        else:
            return torch.stack(reps).to(torch.float64), torch.stack(targets), None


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
            p["lr"] = rate
        self._rate = rate
        self.optimizer.step()

    def rate(self, step=None):
        "Implement `lrate` above"
        if step is None:
            step = self._step
        return self.factor * (
            self.model_size ** (-0.5)
            * min(step ** (-0.5), step * self.warmup ** (-1.5))
        )


def get_std_opt(
    model, factor, training_steps, lr=0, betas=(0.9, 0.98), eps=1e-9, weight_decay=0.0
):
    # training_steps = n_epohs* n_batches
    return NoamOpt(
        model.encoder.d_model,
        factor,
        0.3 * training_steps,
        torch.optim.Adam(
            model.parameters(), lr=lr, betas=betas, eps=eps, weight_decay=weight_decay
        ),
    )


# compute gini
# The minimum value is 0 when all measurements are equal and the theoretical maximum is 1
# for an infinitely large set of observations where all measurements but one has a
# value of 0, which is the ultimate inequalit
def gini(array):  # max_abs_freq
    """Calculate the Gini coefficient of a numpy array."""
    # based on bottom eq:
    # http://www.statsdirect.com/help/generatedimages/equations/equation154.svg
    # from:
    # http://www.statsdirect.com/help/default.htm#nonparametric_methods/gini.htm
    # All values are treated equally, arrays must be 1d:
    array = array.flatten()  # [:int(max_abs_freq + 1)]
    # Values must be sorted:
    array = np.sort(array)
    # Index per array element:
    index = np.arange(1, array.shape[0] + 1)
    # Number of array elements:
    n = array.shape[0]
    # Gini coefficient:
    return (np.sum((2 * index - n - 1) * array)) / (n * np.sum(array))
