import torch
import numpy as np
import os
from sklearn.model_selection import train_test_split

from utils import one_hot, load_model

DATASETS_PATHS = {
    "test_mnist": "MNIST/excluded_1_9/test_dataset_normalized.pt",
    "train_mnist": "MNIST/excluded_1_9/train_dataset_normalized.pt",
    "cifar10": "CIFAR10/mycifar10.pt",
    "synt": "SyntImgs/synt.pt",
    "gap9_mnist": "MNIST/excluded_1_9/train_GAP_9_normalized.pt",  # ADD TEST GAP TOO
}

# TODO: automatize the max number of instances for the train_mnist
#       and the test_size for train_val_split, but this depends on the model and specific run... this is a fucking mess :'(

"""
PROBLEMS:
- The gap detection results that I have for training data are for the first samples (randomize=False). I
should verify them again for randomized sample, to make sure it's not a representative result (it does not seem
like it, cause they are similar to the test mnist results, but still...)
- Collecting now the data to do the plot of training acc vs of gaps detected (in gap and cifar) for a suertrained
model (Gonzalo_MLP or multiLP_ADAM). But I'll be using only a random set of the training dataset. Do this first to get a sense,
but later confirm the results for the whole training set 
- Do a complete pipeline of grads dataset computation + gap detection, so we don't have to save so many datasets.

"""


class GradsWo:
    def __init__(
        self, model_name, device, parent_path, folder="/results", wfile="best_model"
    ) -> None:
        self.device = device
        self.data_path = os.path.join(parent_path, "data")
        self.model_name = model_name
        self.wfile = wfile
        self.model = load_model(
            model_name, wfile=wfile, save_dir=parent_path + folder
        ).to(device)

    def create_gap_nongap_dataset(
        self,
        dataset_names=["test_mnist", "cifar10", "synt", "train_mnist"],
        dim=1,
        save=True,
        randomize=True,
    ):
        full_dataset = []
        for name in dataset_names:
            if "train" in name:
                fulldataset = torch.load(
                    os.path.join(
                        self.data_path,
                        DATASETS_PATHS[name],
                    )
                )
                dataset, _ = train_test_split(
                    fulldataset, test_size=0.2, random_state=42  # TEST SIZE: CHANGE
                )
            else:
                dataset = torch.load(
                    os.path.join(
                        self.data_path,
                        DATASETS_PATHS[name],
                    )
                )

            data = self.get_fourierPSD(
                dataset,
                dim=dim,
                mnist_data=True if "mnist" in name else False,
                correct=(
                    True if name == "test_mnist" or name == "train_mnist" else False
                ),  # for now, I'm not including the mispredicted mnist data as gaps
                mispred=False,
                compute_all=(
                    False if name == "test_mnist" or name == "train_mnist" else True
                ),  # compute_all should be true for the gap sets, cause they're all incorrect
                max_number=int(6420 + 7856 - 7301) if name == "train_mnist" else None,
                # on purpose to balance the dataset (cifar is 7856, synt is 6420 and test_mnist correct (nongap) is only 7301)
                randomize=randomize,
            )

            full_dataset.extend(data)
            print(f"Computed fourier for dataset {name}, w/ {len(data)} samples")
            del data

        if save:
            wfile_name = "" if self.wfile == "best_model" else self.wfile
            torch.save(
                full_dataset,
                os.path.join(
                    self.data_path, f"FOURIERWo_{self.model_name}{wfile_name}dataset.pt"
                ),
            )
            print(f"Saved dataset with {len(full_dataset)} samples")
        return full_dataset

    def get_fourierPSD(
        self,
        dataset,
        dim=1,
        mnist_data=True,
        correct=True,
        mispred=False,
        compute_all=False,
        max_number=None,
        randomize=True,
    ):
        """
        Create a dataset of 1D fourier PSD for the
        gradients wrt wo from the loss on the predicted class as GT

        compute_all = computes grads for all samples (for gap, unknown label images)
        mispred = for normal data that was misclassified
        correct = for normal data that was correclty classified only
        Only one of these has to be True.
        """
        data = []
        if correct:
            label = torch.tensor(1)  # NONGAP
        else:
            label = torch.tensor(0)  # GAP

        np.random.seed(0)
        if randomize:
            iter_ixs = np.random.permutation(len(dataset))
        else:
            iter_ixs = np.arange(len(dataset))

        self.model.eval()
        with torch.enable_grad():
            for s_ix in iter_ixs:
                if max_number is None or len(data) < max_number:
                    if mnist_data:
                        x, y = dataset[s_ix]
                        y = torch.tensor(y).unsqueeze(0).to(self.device)
                    else:
                        x = dataset[s_ix]
                    x = x.unsqueeze(0).to(self.device)

                    outs = self.model(x)  # ①
                    # probs = torch.nn.functional.softmax(outs, dim=-1)
                    _, pred = outs.max(1)
                    if (
                        (correct and y.argmax() == pred)
                        or (mispred and y.argmax() != pred)
                        or compute_all
                    ):
                        # tin = time.time()
                        # if correct=True, this only computes the norms for samples where y.argmax() == pred
                        outs.retain_grad()  # same gradients as if you compute wrt classifier.bias
                        # assuming the pred is equivalent to the GT label, this will be true for known inputs
                        # and will allow comparing gradients of gap inputs
                        loss = self.model.compute_loss(
                            outs, torch.tensor(one_hot(pred)).unsqueeze(0)
                        )

                        self.model.zero_grad()
                        loss.backward()  # ④

                        ## Fourier transform on wo_grads
                        if "cnn" in self.model_name or "conv" in self.model_name:
                            if isinstance(
                                self.model.conv1, torch.nn.Sequential
                            ):  # "conv"
                                wo_grads = self.model.conv1[0].weight.grad
                            else:
                                wo_grads = self.model.conv1.weight.grad  # "cnn"
                        elif "vit" in self.model_name:
                            wo_grads = (
                                self.model.encoder.embedding.patch_embeddings.weight.grad
                            )
                        elif "Gonzalo" in self.model_name:
                            wo_grads = self.model.encoder[1].weight.grad
                        elif isinstance(self.model.encoder, torch.nn.Linear):  # mlp
                            wo_grads = self.model.encoder.weight.grad
                        else:  # for multiLP
                            wo_grads = self.model.encoder[0].weight.grad
                        PSD = self.fourier_transform(wo_grads, dim=dim)
                        average_PSD = PSD.mean(axis=dim - 1)
                        # FILTER very low PSDs components (cause they'll mess with the metrics, although
                        # visually the differences/shape is still obvious)
                        average_PSD[average_PSD < average_PSD.max() / 100] = 0
                        # tout = time.time()
                        x = torch.tensor(
                            average_PSD.flatten(), dtype=torch.float32
                        ).unsqueeze(0)
                        data.append((x, label))
                        del (
                            wo_grads,
                            pred,
                            loss,
                            average_PSD,
                            PSD,
                            x,
                            outs,
                        )
                else:
                    break

        return data

    def fourier_transform(
        self,
        A,
        dim=1,
    ):
        """
        Performs the 1D Fourier Transform of a 2 matrix (per row or per column,
        depending on dim)

        # k and n = 0, ..., 784 -> freq = k / (N * dt), dt = (1/fs)

        I think for each freq component, the fft sums all x data point contributions
        to that freqs

        A (numpy array): 2D array of gradients of the Loss(prediction) wrt
        the first layer's weights; size = (hidden_size, input_size)
        dim (int): which dimension to transform; dim=1 means to compute the fourier
        for each row/hidden neuron (across input pixels)
        """
        if len(A.shape) > 2:
            A = A.view(A.shape[0], -1)
        freq_dim = A.shape[dim]
        # fft across one of the dimensions (the same as doing a for loop for each of them)
        A_fft = np.fft.fft(
            A.cpu().detach().numpy(), n=freq_dim, axis=dim
        )  # transforms each row of the input -> fourier across columns (input_dims)
        A_fft_shifted = np.fft.fftshift(A_fft)  # center 0 freq
        PSD = np.abs(A_fft_shifted) ** 2
        return PSD


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # models = ["multiLP_ADAM", "mlp_ADAM"]
    # wfile= "best_model" #"epoch0" best_model
    # parent_path = os.getcwd()

    # for model_name in models:
    #     dataset_creator = GradsWo(model_name, device, parent_path, folder="/results", wfile=wfile)
    #     full_dataset = dataset_creator.create_gap_nongap_dataset(
    #         dataset_names=["test_mnist", "cifar10", "synt", "train_mnist"],
    #         dim=1,
    #         save=True,
    #         randomize=False
    #     )

    model_name = "mlp_zoomin"  # "Gonzalo_MLP"
    wfiles = [f"epoch0_b{i}" for i in range(0, 40, 15)]
    wfiles.extend(
        [
            "best_model",
            "epoch0",
            "epoch10",
            "epoch80",
            "final_model",
        ]
    )  # "best_model", "epoch0", "epoch10", "epoch30", "epoch50",
    # #model_name = "Gonzalo_MLP_ADAM"
    # model_name = "cnn_3"  # "Gonzalo_MLP"
    # wfiles = ["epoch0", "epoch3", "epoch10", "best_model", "final_model"]
    #model_name = "Gonzalo_MLP_ADAM"
    parent_path = os.getcwd()

    for wfile in wfiles:
        dataset_creator = GradsWo(
            model_name, device, parent_path, folder="/results", wfile=wfile
        )  # SIGMOID_TRAINING
        full_dataset = dataset_creator.create_gap_nongap_dataset(
            dataset_names=["cifar10", "train_mnist"],  # "cifar10",
            dim=1,
            save=True,
            randomize=True,  # Just using a sample of training dataset for now (AND OF CORRECTLY PREDICTED SAMPLES)
        )
        del dataset_creator
