from pathlib import Path
import csv
import json

import yaml


def set_dir(path):
    dir_path = Path(path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def get_yaml_data(path):
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as file_obj:
        return yaml.safe_load(file_obj) or {}


def set_yaml_file(path, data):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file_obj:
        yaml.safe_dump(data, file_obj, sort_keys=False)


def get_json_data(path):
    file_path = Path(path)
    with file_path.open("r", encoding="utf-8") as file_obj:
        return json.load(file_obj)


def set_json_file(path, data):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file_obj:
        json.dump(data, file_obj, indent=2)


def set_text_file(path, text):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8") as file_obj:
        file_obj.write(text)


def set_csv_rows(path, rows, field_names):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    with file_path.open("w", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=field_names)
        writer.writeheader()
        for row in rows:
            writer.writerow(row)


def set_csv_row(path, row, field_names):
    file_path = Path(path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    has_file = file_path.exists()
    with file_path.open("a", encoding="utf-8", newline="") as file_obj:
        writer = csv.DictWriter(file_obj, fieldnames=field_names)
        if not has_file:
            writer.writeheader()
        writer.writerow(row)
