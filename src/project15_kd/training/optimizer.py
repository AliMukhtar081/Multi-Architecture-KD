import torch


def get_trainable_params(trainable_obj):
    if hasattr(trainable_obj, "parameters"):
        return trainable_obj.parameters()
    if isinstance(trainable_obj, (list, tuple)):
        param_list = []
        for item in trainable_obj:
            if item is None:
                continue
            if hasattr(item, "parameters"):
                param_list.extend(list(item.parameters()))
            else:
                param_list.extend(list(item))
        return param_list
    return trainable_obj


def get_optimizer(trainable_obj, config_data):
    opt_data = config_data["optimizer"]
    param_list = get_trainable_params(trainable_obj)
    optimizer_map = {
        "sgd": lambda: torch.optim.SGD(
            param_list,
            lr=opt_data["lr"],
            momentum=opt_data["momentum"],
            weight_decay=opt_data["weight_decay"],
        ),
    }
    return optimizer_map[opt_data["name"]]()
