import torch


def get_topk_value(logits, target, top_k):
    with torch.no_grad():
        _, pred = logits.topk(top_k, dim=1)
        target_view = target.view(-1, 1)
        correct = pred.eq(target_view)
        return correct.any(dim=1).float().mean().item() * 100.0


def get_metric_data(logits, target):
    return {
        "top1": get_topk_value(logits, target, 1),
        "top5": get_topk_value(logits, target, min(5, logits.size(1))),
    }
