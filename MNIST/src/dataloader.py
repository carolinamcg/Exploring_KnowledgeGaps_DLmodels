import torch
from torchvision.transforms import v2
from torchvision import datasets
from torch.utils.data import Dataset
import numpy as np


class AugmentedMNISTDataset(Dataset):
    def __init__(self, mnist_dataset, mean=0.1307, std=0.3081):
        """
        Initializes the dataset with the MNIST data.
        :param mnist_dataset: A torchvision.datasets.MNIST object.
        :param mean: the mean of MNIST dataset. This is used to standardize each image to a distribuiton N(0, 1)
        :param std: the std of MNIST dataset. This is used to standardize each image to a distribuiton N(0, 1)
        """
        self.mnist_dataset = mnist_dataset

        # Define the transformations
        self.transform = v2.Compose(
            [
                # transforms.ToTensor(),
                v2.ColorJitter(brightness=0.5, contrast=0.5),
                v2.RandomRotation(30),
                v2.RandomAffine(
                    degrees=0, translate=(0.1, 0.1)
                ),  # horizontal and vertcial shifts
                # v2.ToDtype(torch.float32, scale=True),  # Normalize expects float input
            ]
        )

        self.normalize = v2.Normalize((mean,), (std,))

    def __len__(self):
        """
        Returns the total number of items in the dataset.
        """
        return len(self.mnist_dataset)

    def __getitem__(self, idx):
        """
        Retrieves the item at the specified index.
        :param idx: The index of the item.
        """
        image, label = self.mnist_dataset[idx]

        # Apply the transformations
        image = self.transform(image)

        # Add Gaussian noise
        if np.random.uniform() > 0.2:
            noise = torch.randn(image.size()) * 0.1  # Adjust the noise level here
            image += noise
            image = torch.clamp(
                image, 0, 1
            )  # Ensure the pixel values are still between 0 and 1

        image = self.normalize(image)

        return image, label


#TODO: don't use an excel for all_probs=False. Just use the same dataset and compute the max prob for each agent
# it might be faster. I think the excel is slowing down the training of only predprobs 
class MetaDataset(Dataset):
    def __init__(self, agents_dataset, n_agents, allprobs_dataset=None):
        """
        Initializes the dataset excel data: img index in the respective dataset,
        img MNIST gt class, each agent's (pred) probs
        :param mnist_dataset: A torchvision.datasets.MNIST object.
        :param mean: the mean of MNIST dataset. This is used to standardize each image to a distribuiton N(0, 1)
        :param std: the std of MNIST dataset. This is used to standardize each image to a distribuiton N(0, 1)
        """
        self.dataset = agents_dataset  # metadata and (max) pred probs already computed
        self.agent_cols = list(range(2, n_agents + 2))
        self.allprobs_dataset = allprobs_dataset
         # torch array with size (dataset_len, n_agents*10)

    def __len__(self):
        """
        Returns the total number of items in the dataset.
        """
        return len(self.dataset)

    def __getitem__(self, idx):
        """
        Retrieves the item at the specified index.
        :param idx: The index of the item.
        """
        label = self.dataset["Y"].iloc[idx]
        ix_mnist_lbl = list(
            self.dataset.iloc[idx, [0, 1]]
        )  # for identification of the orginal image and number, if needed

        if self.allprobs_dataset is not None:
            # input is all probs of all agents
            input = self.allprobs_dataset[idx].clone().detach()
        else:
            # input is the (max) pred prob of each agent
            input = torch.tensor( list(self.dataset.iloc[idx, self.agent_cols]), dtype=torch.float32)
        # input = softnmax probabilities, so its already normalized between 0 and 1

        return (
            input,
            torch.tensor(label, dtype=torch.float32),
            ix_mnist_lbl,
        )


if __name__ == "__main__":
    # Usage
    mnist_train = datasets.MNIST(root="./data", train=True, download=False)
    mnist_test = datasets.MNIST(root="./data", train=False, download=False)

    augmented_train = AugmentedMNISTDataset(mnist_train)
    augmented_test = AugmentedMNISTDataset(mnist_test)

    # Example DataLoader
    train_loader = torch.utils.data.DataLoader(
        augmented_train, batch_size=64, shuffle=True
    )
    test_loader = torch.utils.data.DataLoader(
        augmented_test, batch_size=64, shuffle=False
    )
