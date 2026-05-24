from pathlib import Path
import tempfile

import torch
from torch import nn


def get_module_type_set(module_name_list):
    module_map = {
        "Linear": nn.Linear,
    }
    return {module_map[module_name] for module_name in module_name_list}


def get_compressed_model(model, compression_data):
    method_name = compression_data.get("method", "")
    backend_name = compression_data.get("backend", "")
    if backend_name:
        torch.backends.quantized.engine = backend_name
    dtype_name = compression_data.get("dtype", "qint8")
    dtype_map = {
        "qint8": torch.qint8,
        "float16": torch.float16,
    }
    method_map = {
        "dynamic_quantization": lambda: torch.ao.quantization.quantize_dynamic(
            model,
            get_module_type_set(compression_data.get("modules", ["Linear"])),
            dtype=dtype_map[dtype_name],
        ),
    }
    return method_map[method_name]()


def get_file_size_mb(path):
    return Path(path).stat().st_size / (1024 * 1024)


def get_serialized_model_size_mb(model):
    with tempfile.NamedTemporaryFile(suffix=".pt") as tmp_file:
        torch.save(model.state_dict(), tmp_file.name)
        return get_file_size_mb(tmp_file.name)


def get_size_reduction_pct(baseline_size_mb, compressed_size_mb):
    if baseline_size_mb in ("", None) or compressed_size_mb in ("", None):
        return ""
    if float(baseline_size_mb) == 0.0:
        return 0.0
    return (float(baseline_size_mb) - float(compressed_size_mb)) / float(baseline_size_mb) * 100.0


def get_accuracy_drop(baseline_top1, compressed_top1):
    if baseline_top1 in ("", None) or compressed_top1 in ("", None):
        return ""
    return float(baseline_top1) - float(compressed_top1)
