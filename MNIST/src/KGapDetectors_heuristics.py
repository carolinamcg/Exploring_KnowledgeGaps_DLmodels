import torch
import numpy as np
import os
import re
from collections import OrderedDict
import matplotlib.pyplot as plt

from utils import one_hot, load_model

# By order in the saved datasets
DATASETS_PATHS = {
    "test_mnist": {
        "mlp": 7301,
        "mlp_2": 7302,
        "multiLP": 7677,
        "multiLP_ADAM": 7752,
        "mlp_ADAM": 7138,
        "cnn": 7792,
        "cnn_2": 7686,
        "cnn_3": 7239,
        "cnn_overfitted": 7675,
        "conv": 7757,
        "vit": 7764,
        "vit_2": 7594,
        "vit_3": 7399,
        "vit_4": 7749,
        "vit_4epoch0": 7286,
    },
    "cifar10": 7856,
    "synt": 6420,
    "train_mnist": 6975,
    # "gap9_mnist"
}

# TODO: plot some fouriers for mlp_2, multiLP to make sure it holds. But it seems so
# how to use this w/ othr architectures?
# How to do it for CNNs with stride < kernel size? Do just the grads wrt to the kernel?
# Or try to propagate and mimic the kernel across img?
# Do this first for ViT?


class DetectorWoFourier:
    def __init__(self, model_name, device, parent_path) -> None:
        self.device = device
        self.data_path = os.path.join(parent_path, "data")
        self.model_name = model_name

    def compute_1thdiff(self, shiftedPSD):
        diff_PSD = np.abs(np.diff(shiftedPSD, append=np.asarray(shiftedPSD[-1])))
        return diff_PSD

    def KGap_metric_v1thdiff(self, fft_mean_mag, freq, normalize):
        if normalize:
            fft_mean_mag = (fft_mean_mag - fft_mean_mag.min()) / (
                fft_mean_mag.max() + 1e-30
            )
        diff_PSD = self.compute_1thdiff(fft_mean_mag)
        freq_max = fft_mean_mag.argmax()
        low_freqs = np.where(np.abs(freq) < 0.006)[0]
        if low_freqs.shape[0] == 1:  # just the 0 freq
            low_freqs = np.arange(
                low_freqs[0] - 1, low_freqs[0] + 2
            )  # low_freqs = where the peak should be if there's a gap
        zero_counts = np.where(np.isclose(diff_PSD, 0))[0].shape[0]
        if low_freqs.shape[0] < 5:
            # in cnns, much less peaks and entropy, cause freq dim is much smaller...
            peak_pos = np.where(diff_PSD > 0.1)[0]
        else:
            peak_pos = np.where(diff_PSD > diff_PSD.max() / 2)[0]
        peak_counts = peak_pos.shape[0]

        if zero_counts / diff_PSD.shape[0] < 0.1:  # GINI < 0.6
            # extreme case of noise: in the case of noise that does not have a strong
            # 0 freq, the entropy is going to be much high and its going to look more
            # with an uniform dist (lower gini)
            return 0
        elif np.isclose(
            zero_counts / diff_PSD.shape[0], 1
        ):  # CHANGED!!! Just to check something
            return 0
        elif freq_max in low_freqs and peak_counts == 2:
            # only 1 actual peak (2 in 1th diff) around the 0 freq
            return 0
        elif (
            peak_counts <= low_freqs.shape[0]
            and np.all([p in low_freqs for p in peak_pos])  # PEAKS ALL INSIDE LOW FREQS
            # and np.where(np.diff(peak_pos) != 1)[0].shape[0] == 0 #they are all consecutive
        ):
            # (THICK PEAK AROUND 0)
            return 0
        else:
            return 1

    def KGAPdetection(self, dataset, dataset_name, normalize=True):
        # freq_dim is input dimension/neurons
        n_correct, acc = 0, 0
        freq_dim = dataset[0][0].shape[-1]
        all_zeros = 0
        # print(f"Frequency dimension = {freq_dim}, fs=1")
        freq = np.fft.fftshift(np.fft.fftfreq(freq_dim))
        for s_ix in range(len(dataset)):
            x, y = dataset[s_ix][0][0].cpu().detach().numpy(), dataset[s_ix][1]
            if np.count_nonzero(x) == 0:
                all_zeros += 1
            pred = self.KGap_metric_v1thdiff(x, freq, normalize=normalize)
            if pred == y.item():  # 0 means GAP, 1 non-gap
                n_correct += 1

            if "mnist" in dataset_name and y.item() != 1:
                print(f"TROUBLE: sample labeled as gap/0 in {dataset_name}")
            elif "mnist" not in dataset_name and y.item() != 0:
                print(f"TROUBLE: sample labeled as nongap/1 in {dataset_name}")

        acc = (n_correct) / len(dataset)
        print(f"Accuracy for dataset {dataset_name}: {np.round(acc, 5)}")
        print(all_zeros / len(dataset))
        del freq, x, y, pred
        return n_correct, acc

    def load_data(self, wfile):
        filename = f"FOURIERWo_{self.model_name}{wfile}dataset.pt"
        dataset = torch.load(os.path.join(self.data_path, filename))
        print(os.path.join(self.data_path, filename))
        # this dataset has the fourier PSD of dL(pred)/dWo for the respective model, already
        # shifted (0-freq in the center), averaged across hidden neurons and filtered
        return dataset

    def process_datasets(
        self,
        wfile,
        datasets_names=["test_mnist", "cifar10", "synt", "train_mnist"],
        normalize=True,
    ):
        """
        ATTENTION: datasets_names here have to be in the same order as they were stored
        in the data file, so the retrieved part of this file corresponds to the wanted
        data
        """
        i = 0
        print(f"*** Evaluating knowledge of model {self.model_name} ***")
        results = {}
        wfile = wfile if wfile != "best_model" else ""
        dataset = self.load_data(wfile)
        for dataname in datasets_names:
            if dataname == "test_mnist":
                last_pos = DATASETS_PATHS[dataname][f"{self.model_name}{wfile}"]
            else:
                last_pos = DATASETS_PATHS[dataname]

            n_correct, acc = self.KGAPdetection(
                dataset[i : i + last_pos],
                dataname,
                normalize=normalize,
            )
            results[dataname] = [n_correct, acc]
            i = i + last_pos
        del dataset
        return results


class EpochComparison(DetectorWoFourier):
    def __init__(self, model_name, device, parent_path, folder="results") -> None:
        super().__init__(model_name, device, parent_path)
        self.model_dir = os.path.join(parent_path, f"{folder}/{model_name}")
        self.log_path = os.path.join(self.model_dir, "training.log")
        self.memory = {}
        self.epoch_metrics = []
        self.metric = "Acc"  # TODO: enable selection of metric(s)
        self.all_epochs_ldict = {}

    def read_logfile(self, epochs, batches=None):
        match = re.compile("(?P<Key>[#A-z1-9]+)=(?P<Number>[0-9.]+)")
        epoch_match = re.compile(r"\b" + re.escape("Epoch ") + r"\b\s*([^:]*):")
        batch_match = re.compile(r"\b" + re.escape("Batch ") + r"\b\s*([^:]*)-")

        with open(self.log_path, "r") as file:
            lines = file.readlines()

        matching_lines = [
            line
            for line in lines
            if any(epoch in line for epoch in epochs) and "Train time" not in line
        ]
        for line in matching_lines:
            epoch_number = epoch_match.findall(line)[0]
            if epoch_number == "0" and batches is not None:
                batch_find = batch_match.findall(line)  # there's only one match or none
                batch_number = 10000 if len(batch_find) == 0 else int(batch_find[0])
                if batch_number in batches or batch_number == 10000:
                    # get only the bacthes that are requested in the wfiles
                    # empty batch number=end of epoch 0
                    ldic = dict(
                        [(k, v) for k, v in match.findall(line) if not k.isdigit()]
                    )
                    if int(epoch_number) not in self.all_epochs_ldict.keys():
                        self.all_epochs_ldict[int(epoch_number)] = {}
                    self.all_epochs_ldict[int(epoch_number)][batch_number] = ldic
            else:
                ldic = dict([(k, v) for k, v in match.findall(line) if not k.isdigit()])
                self.all_epochs_ldict[int(epoch_number)] = ldic

    def compute_metrics(
        self,
        wfiles,
        datasets_names=["test_mnist", "cifar10", "synt", "train_mnist"],
        normalize=True,
        plot=True,
    ):
        epochs, batches = [], None
        for wfile in wfiles:
            data_results = self.process_datasets(
                wfile,
                datasets_names,
                normalize,
            )

            # get epoch metrics
            weights_path = os.path.join(
                self.model_dir, "weights/{}".format(f"{wfile}.pth")
            )
            w_dict = torch.load(weights_path)
            epoch = w_dict["epoch"]
            epochs.append(f"Epoch {epoch}:")

            print(f"Finished epoch {epoch} saved in file {wfile}")

            if "_b" in wfile:
                if batches is None:
                    batches = []
                batch_number = w_dict["batch"]
                batches.append(batch_number)
                if epoch not in self.memory.keys():  # CHECK THIS
                    self.memory[epoch] = {}
                self.memory[epoch][batch_number] = data_results
            elif epoch in self.memory.keys():
                self.memory[epoch][
                    10000
                ] = data_results  # end of the epoch, after last batch
            else:
                self.memory[epoch] = data_results

            del weights_path, data_results

        d = self.read_logfile(epochs, batches)
        print(f"All epoch analyzed={epochs}")

        if plot:
            sorted_dict = OrderedDict(
                sorted(self.all_epochs_ldict.items())
            )  # ordering by keys (epochs) in ascending order
            # for metric in self.metrics:
            x_axis = []
            y_axis = [[] for _ in datasets_names]
            notes = []
            for e, m_values in sorted_dict.items():
                if type(list(m_values.keys())[0]) is not int: #no batches inside
                    x_axis.append(
                        float(m_values["train_" + self.metric])
                    )  # train acc for epochs
                    for d in range(len(datasets_names)):
                        y_axis[d].append(
                            self.memory[e][datasets_names[d]][-1]
                        )  # gap detection acc
                    notes.append(
                            (e, round(y_axis[-1][-1], 3))
                        )  # make annotations with (epoch, train gap detection acc)
                else:
                    sorted_epoch = OrderedDict(sorted(m_values.items()))
                    for b, bm_values in sorted_epoch.items():
                        metric_name = (
                            "train_" + self.metric if b == 10000 else self.metric
                        )
                        x_axis.append(
                            float(bm_values[metric_name])
                        )  # train acc for batch or for the end of this epoch (last batch of epoch 0 )
                        for d in range(len(datasets_names)):
                            y_axis[d].append(
                                self.memory[e][b][datasets_names[d]][-1]
                            )  # gap detection acc
                        notes.append(
                            (e, round(y_axis[-1][-1], 3))
                        )  # make annotations with (epoch, train gap detection acc)

            for d in range(len(datasets_names)):
                plt.scatter(x_axis, y_axis[d], label=datasets_names[d])

            print(len(x_axis))
            
            for i, txt in enumerate(notes):
                plt.annotate(str(txt), (x_axis[i] + 0.00001, y_axis[-1][i] + 0.00001))
                # plt.annotate(str(txt), ( (x_axis[0] + (x_axis[-1]-x_axis[0])/2), y_axis[0][0]-0.001*i))

            plt.xlabel("Epoch's Training Accuracy")
            plt.ylabel("Gap Detection Accuracy")
            plt.legend()
            plt.grid()
            plt.savefig(os.path.join(self.model_dir, "gap_detection_plot.png"))


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # model_names = ["multiLP_ADAM", "mlp_ADAM"] #["cnn", "cnn_2", "cnn_3"] #["mlp", "mlp_2", "multiLP"]
    # wfile = "best_model"
    # parent_path = os.getcwd()

    # for model_name in model_names:
    #     gapdetective = DetectorWoFourier(model_name, device, parent_path)
    #     _ = gapdetective.process_datasets(
    #         wfile,
    #         datasets_names=["test_mnist", "cifar10", "synt", "train_mnist"],
    #         normalize=True,
    #     )
    # model_name = "Gonzalo_MLP"
    # folder = "SIGMOID_TRAINING/results"
    # wfiles = ["best_model", "epoch0", "epoch10", "epoch30", "epoch50", "epoch70", "final_model"]
    # model_name = "multiLP_ADAM3" #"Gonzalo_MLP"
    # folder = "results"
    # wfiles= ["best_model", "epoch0", "epoch10", "epoch20", "epoch50", "epoch80", "epoch100", "epoch150", "epoch200", "final_model"]
    # model_name = "Gonzalo_MLP_ADAM"
    # folder = "results"
    # wfiles= ["best_model", "epoch60", "epoch100"]
    model_name = "multiLP_ADAM_zoomin2"
    folder = "results"
    wfiles = [
        "epoch0_b0",
        "epoch0_b1",
        "epoch0_b16",
        "epoch0_b31",
        "epoch0",
        "epoch10",
        "epoch40",
        "final_model",
    ]  # 1 4 10 20 42 47 81
    # model_name = "Gonzalo_MLP_zoomin"  # "Gonzalo_MLP"
    # folder = "results"
    # wfiles = [f"epoch0_b{i}" for i in range(0, 40, 15)]
    # wfiles.extend(
    #     [
    #         "best_model",
    #         "epoch0",
    #         "epoch40",
    #         "epoch80",
    #         "final_model",
    #     ]
    # )
    # model_name = "cnn_3"  # "Gonzalo_MLP"
    # wfiles = ["epoch0", "epoch3", "epoch10", "best_model", "final_model"]
    # folder = "results"
    # model_name = "mlp_zoomin"  # "Gonzalo_MLP"
    # wfiles = [f"epoch0_b{i}" for i in range(0, 40, 15)]
    # wfiles.extend(
    #     [
    #         "best_model",
    #         "epoch0",
    #         "epoch10",
    #         "epoch80",
    #         "final_model",
    #     ]
    # )
    parent_path = os.getcwd()

    model_gapdetective = EpochComparison(model_name, device, parent_path, folder=folder)
    _ = model_gapdetective.compute_metrics(
        wfiles,
        datasets_names=["cifar10", "train_mnist"],  # "cifar10",
        normalize=True,
        plot=True,
    )


"""
RESULTS:

/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_mlpdataset.pt
*** Evaluating knowledge of model mlp ***
Accuracy for dataset test_mnist: 0.97699
Accuracy for dataset cifar10: 0.99071
Accuracy for dataset synt: 0.82617
Accuracy for dataset train_mnist: 0.97419
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_mlp_2dataset.pt
*** Evaluating knowledge of model mlp_2 ***
Accuracy for dataset test_mnist: 0.97672
Accuracy for dataset cifar10: 0.99071
Accuracy for dataset synt: 0.82617
Accuracy for dataset train_mnist: 0.97663
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_multiLPdataset.pt
*** Evaluating knowledge of model multiLP ***
Accuracy for dataset test_mnist: 0.97538
Accuracy for dataset cifar10: 0.99071
Accuracy for dataset synt: 0.82617
Accuracy for dataset train_mnist: 0.97563
*** Evaluating knowledge of model multiLP_ADAM ***
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_multiLP_ADAMdataset.pt
Accuracy for dataset test_mnist: 0.97472
Accuracy for dataset cifar10: 0.99071
Accuracy for dataset synt: 0.82617
Accuracy for dataset train_mnist: 0.97477
*** Evaluating knowledge of model mlp_ADAM ***
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_mlp_ADAMdataset.pt
Accuracy for dataset test_mnist: 0.9766
Accuracy for dataset cifar10: 0.99071
Accuracy for dataset synt: 0.82617
Accuracy for dataset train_mnist: 0.97591


/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_cnndataset.pt
*** Evaluating knowledge of model cnn ***
Accuracy for dataset test_mnist: 0.8125
Accuracy for dataset cifar10: 0.99554
Accuracy for dataset synt: 0.90265
Accuracy for dataset train_mnist: 0.82022
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_cnn_2dataset.pt
*** Evaluating knowledge of model cnn_2 ***
Accuracy for dataset test_mnist: 0.76073
Accuracy for dataset cifar10: 0.99325
Accuracy for dataset synt: 0.83427
Accuracy for dataset train_mnist: 0.7805
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_cnn_3dataset.pt
*** Evaluating knowledge of model cnn_3 ***
Accuracy for dataset test_mnist: 0.17254
Accuracy for dataset cifar10: 0.91446
Accuracy for dataset synt: 0.86745
Accuracy for dataset train_mnist: 0.16057
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_cnn_overfitteddataset.pt
*** Evaluating knowledge of model cnn_overfitted ***
Accuracy for dataset test_mnist: 0.16339
Accuracy for dataset cifar10: 0.7794
Accuracy for dataset synt: 0.68053
Accuracy for dataset train_mnist: 0.16975
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_convdataset.pt
*** Evaluating knowledge of model conv ***
Accuracy for dataset test_mnist: 0.79322
Accuracy for dataset cifar10: 0.99427
Accuracy for dataset synt: 0.64019
Accuracy for dataset train_mnist: 0.80487



/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vitdataset.pt
*** Evaluating knowledge of model vit ***
Accuracy for dataset test_mnist: 0.87455
Accuracy for dataset cifar10: 0.86393
Accuracy for dataset synt: 0.72991
Accuracy for dataset train_mnist: 0.87025
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_4dataset.pt
*** Evaluating knowledge of model vit_4 ***
Accuracy for dataset test_mnist: 0.86463
Accuracy for dataset cifar10: 0.84432
Accuracy for dataset synt: 0.7581
Accuracy for dataset train_mnist: 0.84975
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_4epoch0dataset.pt
*** Evaluating knowledge of model vit_4epoch0 ***
Accuracy for dataset test_mnist: 0.85191
Accuracy for dataset cifar10: 0.81925
Accuracy for dataset synt: 0.79299
Accuracy for dataset train_mnist: 0.84588
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_2dataset.pt
*** Evaluating knowledge of model vit_2 ***
Accuracy for dataset test_mnist: 0.77983
Accuracy for dataset cifar10: 0.65122
Accuracy for dataset synt: 0.79642
Accuracy for dataset train_mnist: 0.7633
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_3dataset.pt
*** Evaluating knowledge of model vit_3 ***
Accuracy for dataset test_mnist: 0.09204
Accuracy for dataset cifar10: 0.83745
Accuracy for dataset synt: 0.87243
Accuracy for dataset train_mnist: 0.08746

#WITHOUT THE if low_freqs.shape < 5
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vitdataset.pt
*** Evaluating knowledge of model vit ***
Accuracy for dataset test_mnist: 0.36476
Accuracy for dataset cifar10: 0.99516
Accuracy for dataset synt: 0.96449
Accuracy for dataset train_mnist: 0.35785
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_4dataset.pt
*** Evaluating knowledge of model vit_4 ***
Accuracy for dataset test_mnist: 0.40237
Accuracy for dataset cifar10: 0.99414
Accuracy for dataset synt: 0.96417
Accuracy for dataset train_mnist: 0.39297
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_4epoch0dataset.pt
*** Evaluating knowledge of model vit_4epoch0 ***
Accuracy for dataset test_mnist: 0.27052
Accuracy for dataset cifar10: 0.99325
Accuracy for dataset synt: 0.98598
Accuracy for dataset train_mnist: 0.25649
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_2dataset.pt
*** Evaluating knowledge of model vit_2 ***
Accuracy for dataset test_mnist: 0.36147
Accuracy for dataset cifar10: 0.91981
Accuracy for dataset synt: 0.94283
Accuracy for dataset train_mnist: 0.359
/home/carolina/Anansi/MA/KG/MNIST/data/FOURIERWo_vit_3dataset.pt
*** Evaluating knowledge of model vit_3 ***
Accuracy for dataset test_mnist: 0.00568
Accuracy for dataset cifar10: 0.986
Accuracy for dataset synt: 0.98364
Accuracy for dataset train_mnist: 0.00602
"""
