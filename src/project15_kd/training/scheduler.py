import torch


def get_scheduler(optimizer, config_data):
    sched_data = config_data["scheduler"]
    scheduler_map = {
        "multistep": lambda: torch.optim.lr_scheduler.MultiStepLR(
            optimizer,
            milestones=list(sched_data["milestones"]),
            gamma=sched_data["gamma"],
        ),
        "cosine": lambda: torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer,
            T_max=config_data["trainer"]["epochs"],
        ),
    }
    return scheduler_map[sched_data["name"]]()
