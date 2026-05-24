from torch.utils.data import DataLoader

from project15_kd.data.datasets import get_cifar100_test_set, get_cifar100_train_set


def get_train_loader(config_data, root_dir):
    data_config = config_data["data"]
    train_set = get_cifar100_train_set(data_config, root_dir)
    return DataLoader(
        train_set,
        batch_size=config_data["trainer"]["batch_size"],
        shuffle=True,
        num_workers=config_data["runtime"]["num_workers"],
    )


def get_test_loader(config_data, root_dir):
    data_config = config_data["data"]
    test_set = get_cifar100_test_set(data_config, root_dir)
    return DataLoader(
        test_set,
        batch_size=config_data["trainer"]["batch_size"],
        shuffle=False,
        num_workers=config_data["runtime"]["num_workers"],
    )
