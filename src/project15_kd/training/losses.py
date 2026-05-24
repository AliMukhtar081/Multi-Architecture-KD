from torch import nn


def get_ce_loss():
    return nn.CrossEntropyLoss()
