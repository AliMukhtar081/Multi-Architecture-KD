from copy import deepcopy
from pathlib import Path

from project15_kd.utils.io import get_yaml_data


def get_config_root(config_path):
    file_path = Path(config_path).resolve()
    return next(parent for parent in [file_path] + list(file_path.parents) if parent.name == "configs")


def get_merge_data(left_data, right_data):
    out_data = deepcopy(left_data)
    for key, value in right_data.items():
        left_value = out_data.get(key)
        if isinstance(left_value, dict) and isinstance(value, dict):
            out_data[key] = get_merge_data(left_value, value)
        else:
            out_data[key] = deepcopy(value)
    return out_data


def get_config_data(config_path):
    root_path = get_config_root(config_path)
    seen_paths = set()
    return get_config_file_data(Path(config_path).resolve(), root_path, seen_paths)


def get_config_file_data(file_path, root_path, seen_paths):
    seen_paths.add(file_path)
    file_data = get_yaml_data(file_path)
    out_data = {}
    default_list = file_data.get("defaults", [])
    for default_name in default_list:
        default_path = root_path / f"{default_name}.yaml"
        default_data = get_config_file_data(default_path, root_path, seen_paths)
        out_data = get_merge_data(out_data, default_data)
    file_data.pop("defaults", None)
    out_data = get_merge_data(out_data, file_data)
    seen_paths.remove(file_path)
    return out_data
