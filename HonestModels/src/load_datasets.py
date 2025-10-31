import numpy as np
import torch
from torchvision.transforms import v2
import torchvision


def one_hot(target, num_classes=100):
    """
    Converts a vector with all possible indexes/classes in one-hot encoded matrix
    (len(ids), num_classes)
    """
    return torch.eye(num_classes)[target]


# WHEN TRAINING WITH CIFAR
TRANSFORM_CIFAR = v2.Compose([v2.Grayscale(1), v2.ToTensor()])  # Normalize to [0, 1]]

TRANSFORM_MNIST_GAP = torchvision.transforms.Compose(
    [
        v2.Resize((32, 32)),
        v2.ToTensor(),
    ]  # evaluate on mnist as a gap dataset; therefore, it as to be prerpocessed as the training dataset is
)

# WHEN TRAINING WITH MNIST
TRANSFORM_MNIST = torchvision.transforms.Compose([v2.ToTensor()])

TRANSFORM_CIFAR_GAP = v2.Compose(
    [v2.Grayscale(1), v2.Resize((28, 28)), v2.ToTensor()]  # or v2.CenterCrop(28)?
)  # Normalize to [0, 1]]


def load_torchdataset_train(data_name, DOWNLOAD_PATH="./data/", asgap=False):
    print(f"Loading {data_name} train set")
    if data_name == "cifar100":
        train_set = torchvision.datasets.CIFAR100(
            DOWNLOAD_PATH,
            train=True,
            download=False,
            transform=TRANSFORM_CIFAR if not asgap else TRANSFORM_CIFAR_GAP,
            target_transform=lambda target: one_hot(target, num_classes=100),
        )

    elif data_name == "cifar10":
        train_set = torchvision.datasets.CIFAR10(
            DOWNLOAD_PATH,
            train=True,
            download=False,
            transform=TRANSFORM_CIFAR if not asgap else TRANSFORM_CIFAR_GAP,
            target_transform=lambda target: one_hot(target, num_classes=10),
        )

    elif data_name == "MNIST":
        train_set = torchvision.datasets.MNIST(
            DOWNLOAD_PATH,
            train=True,
            download=False,
            transform=TRANSFORM_MNIST if not asgap else TRANSFORM_MNIST_GAP,
            target_transform=lambda target: one_hot(target, num_classes=10),
        )

    return train_set


def load_torchdataset_test(data_name, DOWNLOAD_PATH="./data/", asgap=False):
    if data_name == "cifar100":
        test_set = torchvision.datasets.CIFAR100(
            DOWNLOAD_PATH,
            train=False,
            download=False,
            transform=TRANSFORM_CIFAR if not asgap else TRANSFORM_CIFAR_GAP,
            target_transform=lambda target: one_hot(target, num_classes=100),
        )

    elif data_name == "cifar10":
        test_set = torchvision.datasets.CIFAR10(
            DOWNLOAD_PATH,
            train=False,
            download=False,
            transform=TRANSFORM_CIFAR if not asgap else TRANSFORM_CIFAR_GAP,
            target_transform=lambda target: one_hot(target, num_classes=10),
        )

    elif data_name == "MNIST":
        test_set = torchvision.datasets.MNIST(
            DOWNLOAD_PATH,
            train=False,
            download=False,
            transform=TRANSFORM_MNIST if not asgap else TRANSFORM_MNIST_GAP,
            target_transform=lambda target: one_hot(target, num_classes=10),
        )
    return test_set
