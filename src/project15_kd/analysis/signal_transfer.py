from project15_kd.analysis.tables import (
    get_ce_map,
    get_gap_closed,
    get_run_data,
    get_run_path,
    get_summary_path,
    get_teacher_data,
)
from project15_kd.evaluation.compression import get_size_reduction_pct


def get_signal_name(run_data):
    distill_data = run_data["config_data"].get("distill", {})
    signal_name = distill_data.get("signal_type", "")
    if signal_name:
        return signal_name
    if run_data["config_data"]["experiment"]["train_mode"] == "student_kd":
        return "logits"
    return run_data["config_data"]["experiment"]["name"]


def get_signal_transfer_rows(root_dir, teacher_run, ce_runs, run_list):
    teacher_data = get_teacher_data(root_dir, teacher_run)
    teacher_top1 = teacher_data["summary_data"]["top1"]
    ce_map = get_ce_map(root_dir, ce_runs)
    row_list = []
    for run_name in run_list:
        run_data = get_run_data(root_dir, run_name)
        summary_data = run_data["summary_data"]
        student_name = summary_data["student_model"]
        ce_top1 = ce_map[student_name]["summary_data"]["top1"]
        row_list.append(
            {
                "student_model": student_name,
                "signal": get_signal_name(run_data),
                "accuracy": summary_data["top1"],
                "ce_top1": ce_top1,
                "gain_over_ce": summary_data["top1"] - ce_top1,
                "gain_over_logit_kd": "",
                "teacher_gap": teacher_top1 - summary_data["top1"],
                "gap_closed_pct": get_gap_closed(teacher_top1, ce_top1, summary_data["top1"]),
                "params": summary_data["params"],
                "flops": summary_data["flops"],
                "latency_ms": summary_data["latency_ms"],
                "model_size_mb": summary_data["model_size_mb"],
                "extra_train_params": summary_data.get("extra_train_params", ""),
                "training_overhead_mb": summary_data.get("training_overhead_mb", ""),
                "run_path": summary_data["run_path"],
            }
        )
    baseline_map = {}
    for row in row_list:
        if row["signal"] == "logits":
            baseline_map[row["student_model"]] = row["accuracy"]
    for row in row_list:
        if row["student_model"] in baseline_map:
            row["gain_over_logit_kd"] = row["accuracy"] - baseline_map[row["student_model"]]
    return teacher_data, sorted(row_list, key=lambda row: (row["student_model"], row["signal"]))


def get_compression_rows(root_dir, baseline_run, run_list):
    baseline_data = get_run_data(root_dir, baseline_run)
    baseline_summary = baseline_data["summary_data"]
    row_list = [
        {
            "student_model": baseline_summary["student_model"],
            "method": "baseline",
            "accuracy": baseline_summary["top1"],
            "source_accuracy": baseline_summary["top1"],
            "accuracy_drop": 0.0,
            "size_reduction_pct": 0.0,
            "params": baseline_summary["params"],
            "flops": baseline_summary["flops"],
            "latency_ms": baseline_summary["latency_ms"],
            "model_size_mb": baseline_summary["model_size_mb"],
            "run_path": baseline_summary["run_path"],
        }
    ]
    for run_name in run_list:
        run_path = get_run_path(root_dir, run_name)
        if not run_path.exists() or not get_summary_path(run_path).exists():
            continue
        run_data = get_run_data(root_dir, run_name)
        summary_data = run_data["summary_data"]
        compression_data = run_data["config_data"].get("compression", {})
        source_run = compression_data.get("source_run", baseline_run)
        source_data = get_run_data(root_dir, source_run)
        source_summary = source_data["summary_data"]
        source_top1 = source_summary["top1"]
        source_size_mb = source_summary["model_size_mb"]
        row_list.append(
            {
                "student_model": summary_data["student_model"],
                "method": compression_data.get("name", run_data["config_data"]["experiment"]["name"]),
                "accuracy": summary_data["top1"],
                "source_accuracy": source_top1,
                "accuracy_drop": source_top1 - summary_data["top1"],
                "size_reduction_pct": get_size_reduction_pct(source_size_mb, summary_data["model_size_mb"]),
                "params": summary_data["params"],
                "flops": summary_data["flops"],
                "latency_ms": summary_data["latency_ms"],
                "model_size_mb": summary_data["model_size_mb"],
                "run_path": summary_data["run_path"],
            }
        )
    return baseline_data, row_list
