from project15_kd.training.engine import get_eval_epoch_data


def get_eval_data(model, loader, loss_fn, device):
    return get_eval_epoch_data(model, loader, loss_fn, device)
