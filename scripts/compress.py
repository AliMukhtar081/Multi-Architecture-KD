from copy import deepcopy
from pathlib import Path
import argparse
import sys

import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project15_kd.analysis.tables import get_run_path
from project15_kd.data.loaders import get_test_loader
from project15_kd.evaluation.benchmark import get_benchmark_data
from project15_kd.evaluation.compression import get_compressed_model, get_serialized_model_size_mb
from project15_kd.evaluation.evaluate import get_eval_data
from project15_kd.models.factory import get_model
from project15_kd.training.checkpoints import get_checkpoint_data
from project15_kd.training.engine import get_device
from project15_kd.training.losses import get_ce_loss
from project15_kd.utils.config import get_config_data, get_merge_data
from project15_kd.utils.io import (
    get_json_data,
    get_yaml_data,
    set_csv_rows,
    set_dir,
    set_json_file,
    set_text_file,
    set_yaml_file,
)
from project15_kd.utils.logging import get_logger
from project15_kd.utils.registry import set_registry_row
from project15_kd.utils.reproducibility import set_seed
from project15_kd.utils.run_naming import get_run_id, get_run_name_data


def get_arg_data():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--output-root", default="")
    return parser.parse_args()


def set_run_dirs(run_name_data):
    for key, path in run_name_data.items():
        if key.endswith("_dir"):
            set_dir(path)


def get_source_config_data(config_data):
    source_run = get_run_path(ROOT_DIR, config_data["compression"]["source_run"])
    source_config = get_yaml_data(source_run / "config_snapshot.yaml")
    merged_data = deepcopy(source_config)
    merged_data["experiment"] = deepcopy(config_data["experiment"])
    merged_data["runtime"] = get_merge_data(source_config.get("runtime", {}), config_data.get("runtime", {}))
    merged_data["logging"] = get_merge_data(source_config.get("logging", {}), config_data.get("logging", {}))
    merged_data["compression"] = deepcopy(config_data["compression"])
    return merged_data, source_run


def get_summary_data(config_data, run_name_data, source_summary, dry_run):
    run_id = get_run_id(config_data, run_name_data)
    return {
        "run_id": run_id,
        "status": "dry_run" if dry_run else "ready",
        "stage": config_data["experiment"]["stage"],
        "experiment_name": config_data["experiment"]["name"],
        "train_mode": config_data["experiment"]["train_mode"],
        "dataset": config_data["data"]["name"],
        "teacher_model": config_data.get("teacher", {}).get("name", ""),
        "student_model": config_data.get("student", {}).get("name", ""),
        "top1": "",
        "top5": "",
        "teacher_gap": "",
        "gap_closed_pct": "",
        "params": source_summary.get("params", ""),
        "flops": source_summary.get("flops", ""),
        "latency_ms": "",
        "model_size_mb": "",
        "best_epoch": source_summary.get("best_epoch", ""),
        "input_size": config_data["data"].get("image_size", ""),
        "resize_policy": config_data["data"].get("resize_mode", "none"),
        "signal_type": config_data.get("distill", {}).get("signal_type", ""),
        "feature_loss": config_data.get("distill", {}).get("feature_loss_type", ""),
        "feature_layer": config_data.get("distill", {}).get("student_layer", ""),
        "embedding_alignment": config_data.get("distill", {}).get("embedding_loss_type", ""),
        "training_overhead_mb": "",
        "extra_train_params": "",
        "compression_method": config_data["compression"]["name"],
        "run_path": str(run_name_data["run_dir"]),
    }


def main():
    arg_data = get_arg_data()
    base_config_data = get_config_data(arg_data.config)
    if arg_data.output_root:
        base_config_data["runtime"]["output_root"] = arg_data.output_root
    config_data, source_run = get_source_config_data(base_config_data)
    set_seed(int(config_data["runtime"]["seed"]))
    run_name_data = get_run_name_data(config_data, ROOT_DIR)
    set_run_dirs(run_name_data)
    log_file = run_name_data["logs_dir"] / "compress.log"
    logger = get_logger("compress", log_file)
    logger.info("run_dir=%s", run_name_data["run_dir"])
    logger.info("source_run=%s", source_run)
    source_summary = get_json_data(source_run / "summary.json")
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    summary_data = get_summary_data(config_data, run_name_data, source_summary, arg_data.dry_run)
    set_json_file(run_name_data["run_dir"] / "summary.json", summary_data)
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["item", "value"])
    if arg_data.dry_run:
        set_registry_row(ROOT_DIR, config_data, summary_data)
        logger.info("status=dry_run")
        return
    model = get_model(config_data)
    checkpoint_path = source_run / "checkpoints" / "best.pt"
    state_data = get_checkpoint_data(checkpoint_path)
    model.load_state_dict(state_data["model_state"])
    model = model.cpu().eval()
    compressed_model = get_compressed_model(model, config_data["compression"])
    device = get_device({"runtime": {"device": "cpu"}})
    test_config = deepcopy(config_data)
    test_config["runtime"]["device"] = "cpu"
    test_config["runtime"]["num_workers"] = 0
    test_loader = get_test_loader(test_config, ROOT_DIR)
    loss_fn = get_ce_loss()
    eval_data = get_eval_data(compressed_model, test_loader, loss_fn, device)
    bench_data = get_benchmark_data(compressed_model, test_config, device)
    compressed_state_path = run_name_data["artifacts_dir"] / "compressed_state.pt"
    torch.save(compressed_model.state_dict(), compressed_state_path)
    set_json_file(run_name_data["artifacts_dir"] / "eval.json", eval_data)
    set_json_file(run_name_data["benchmarks_dir"] / "benchmark.json", bench_data)
    set_text_file(run_name_data["predictions_dir"] / "README.txt", "")
    summary_data.update(
        {
            "status": "done",
            "top1": eval_data["top1"],
            "top5": eval_data["top5"],
            "params": source_summary.get("params", bench_data["params"]),
            "flops": source_summary.get("flops", bench_data["flops"]),
            "latency_ms": bench_data["latency_ms"],
            "model_size_mb": get_serialized_model_size_mb(compressed_model),
            "best_epoch": source_summary.get("best_epoch", state_data.get("epoch", "")),
        }
    )
    set_json_file(run_name_data["run_dir"] / "summary.json", summary_data)
    set_registry_row(ROOT_DIR, config_data, summary_data)
    logger.info("status=done")


if __name__ == "__main__":
    main()
