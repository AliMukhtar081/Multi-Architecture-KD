from pathlib import Path

from project15_kd.utils.io import set_csv_row


REGISTRY_FIELDS = [
    "run_id",
    "stage",
    "experiment_name",
    "dataset",
    "teacher_model",
    "student_model",
    "train_mode",
    "temperature",
    "alpha",
    "seed",
    "best_epoch",
    "top1",
    "top5",
    "teacher_gap",
    "gap_closed_pct",
    "params",
    "flops",
    "latency_ms",
    "model_size_mb",
    "input_size",
    "resize_policy",
    "signal_type",
    "feature_loss",
    "feature_layer",
    "embedding_alignment",
    "training_overhead_mb",
    "extra_train_params",
    "compression_method",
    "run_path",
]


def get_registry_row(config_data, summary_data):
    teacher_name = config_data.get("teacher", {}).get("name", "")
    student_name = config_data.get("student", {}).get("name", "")
    distill_data = config_data.get("distill", {})
    data_config = config_data.get("data", {})
    compression_data = config_data.get("compression", {})
    return {
        "run_id": summary_data["run_id"],
        "stage": config_data["experiment"]["stage"],
        "experiment_name": config_data["experiment"]["name"],
        "dataset": data_config["name"],
        "teacher_model": teacher_name,
        "student_model": student_name,
        "train_mode": config_data["experiment"]["train_mode"],
        "temperature": distill_data.get("temperature", ""),
        "alpha": distill_data.get("alpha", ""),
        "seed": config_data["runtime"]["seed"],
        "best_epoch": summary_data.get("best_epoch", ""),
        "top1": summary_data.get("top1", ""),
        "top5": summary_data.get("top5", ""),
        "teacher_gap": summary_data.get("teacher_gap", ""),
        "gap_closed_pct": summary_data.get("gap_closed_pct", ""),
        "params": summary_data.get("params", ""),
        "flops": summary_data.get("flops", ""),
        "latency_ms": summary_data.get("latency_ms", ""),
        "model_size_mb": summary_data.get("model_size_mb", ""),
        "input_size": summary_data.get("input_size", data_config.get("image_size", "")),
        "resize_policy": summary_data.get("resize_policy", data_config.get("resize_mode", "none")),
        "signal_type": summary_data.get("signal_type", distill_data.get("signal_type", "")),
        "feature_loss": summary_data.get("feature_loss", distill_data.get("feature_loss_type", "")),
        "feature_layer": summary_data.get("feature_layer", distill_data.get("student_layer", "")),
        "embedding_alignment": summary_data.get("embedding_alignment", distill_data.get("embedding_loss_type", "")),
        "training_overhead_mb": summary_data.get("training_overhead_mb", ""),
        "extra_train_params": summary_data.get("extra_train_params", ""),
        "compression_method": summary_data.get("compression_method", compression_data.get("name", "")),
        "run_path": summary_data["run_path"],
    }


def set_registry_row(root_dir, config_data, summary_data):
    file_path = Path(root_dir) / "results" / "registry" / "experiment_index.csv"
    row = get_registry_row(config_data, summary_data)
    set_csv_row(file_path, row, REGISTRY_FIELDS)
