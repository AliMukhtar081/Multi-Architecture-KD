from pathlib import Path

from torchvision.datasets import CIFAR100

from project15_kd.data.transforms import get_test_transform, get_train_transform


def get_data_root(data_config, root_dir):
    root_path = Path(data_config["root"])
    if root_path.is_absolute():
        return root_path
    return Path(root_dir) / root_path


def get_cifar100_train_set(data_config, root_dir):
    data_root = get_data_root(data_config, root_dir)
    return CIFAR100(
        root=str(data_root),
        train=True,
        transform=get_train_transform(data_config),
        download=bool(data_config["download"]),
    )


def get_cifar100_test_set(data_config, root_dir):
    data_root = get_data_root(data_config, root_dir)
    return CIFAR100(
        root=str(data_root),
        train=False,
        transform=get_test_transform(data_config),
        download=bool(data_config["download"]),
    )


def get_cifar100_meta(data_config):
    return {
        "dataset_name": data_config["name"],
        "num_classes": data_config["num_classes"],
        "train_size": data_config["train_size"],
        "test_size": data_config["test_size"],
        "image_size": data_config["image_size"],
    }
