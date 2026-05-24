from torchvision import transforms


def get_normalize_transform(data_config):
    mean_list = data_config["normalize_mean"]
    std_list = data_config["normalize_std"]
    return transforms.Normalize(mean=mean_list, std=std_list)


def add_resize_if_needed(step_list, data_config):
    resize_mode = data_config.get("resize_mode", "none")
    image_size = int(data_config["image_size"])
    if resize_mode != "none":
        step_list.append(transforms.Resize((image_size, image_size)))


def get_train_transform(data_config):
    step_list = []
    add_resize_if_needed(step_list, data_config)
    step_list.append(
        transforms.RandomCrop(
            size=data_config["random_crop"],
            padding=data_config["random_crop_padding"],
        )
    )
    if data_config["horizontal_flip"]:
        step_list.append(transforms.RandomHorizontalFlip())
    step_list.extend(
        [
            transforms.ToTensor(),
            get_normalize_transform(data_config),
        ]
    )
    return transforms.Compose(step_list)


def get_test_transform(data_config):
    step_list = []
    add_resize_if_needed(step_list, data_config)
    step_list.extend(
        [
            transforms.ToTensor(),
            get_normalize_transform(data_config),
        ]
    )
    return transforms.Compose(step_list)


def get_preprocess_data(data_config):
    return {
        "image_size": data_config["image_size"],
        "resize_mode": data_config.get("resize_mode", "none"),
        "random_crop": data_config["random_crop"],
        "random_crop_padding": data_config["random_crop_padding"],
        "horizontal_flip": data_config["horizontal_flip"],
        "normalize_mean": list(data_config["normalize_mean"]),
        "normalize_std": list(data_config["normalize_std"]),
        "use_mixup": data_config["use_mixup"],
        "use_cutmix": data_config["use_cutmix"],
    }
