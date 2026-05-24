from pathlib import Path

import torch


def set_checkpoint_file(path, data):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(data, file_path)


def get_checkpoint_data(path):
    file_path = Path(path)
    return torch.load(file_path, map_location="cpu")
