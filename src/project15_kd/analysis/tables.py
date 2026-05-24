from pathlib import Path

from project15_kd.training.checkpoints import get_checkpoint_data
from project15_kd.utils.io import get_json_data, get_yaml_data


def get_run_path(root_dir, run_name):
    run_path = Path(run_name)
    if run_path.is_absolute():
        base_path = run_path
    else:
        base_path = Path(root_dir) / run_path
    summary_path = base_path / "summary.json"
    if summary_path.exists():
        return base_path
    run_dir_list = sorted(path for path in base_path.iterdir() if path.is_dir()) if base_path.exists() else []
    for run_dir in reversed(run_dir_list):
        if (run_dir / "summary.json").exists():
            return run_dir
    return base_path


def get_summary_path(run_path):
    return Path(run_path) / "summary.json"


def get_config_path(run_path):
    return Path(run_path) / "config_snapshot.yaml"


def get_eval_path(run_path):
    return Path(run_path) / "artifacts" / "eval.json"


def get_bench_path(run_path):
    return Path(run_path) / "benchmarks" / "benchmark.json"


def get_checkpoint_path(run_path):
    return Path(run_path) / "checkpoints" / "best.pt"


def get_run_data(root_dir, run_name):
    run_path = get_run_path(root_dir, run_name)
    summary_data = get_json_data(get_summary_path(run_path))
    config_data = get_yaml_data(get_config_path(run_path))
    return {
        "run_path": str(run_path),
        "summary_data": summary_data,
        "config_data": config_data,
    }


def get_teacher_data(root_dir, run_name):
    run_path = get_run_path(root_dir, run_name)
    summary_path = get_summary_path(run_path)
    summary_data = get_json_data(summary_path)
    eval_data = get_json_data(get_eval_path(run_path))
    bench_data = get_json_data(get_bench_path(run_path))
    checkpoint_data = get_checkpoint_data(get_checkpoint_path(run_path))
    if summary_data.get("status") != "done":
        summary_data["status"] = "done"
        summary_data["top1"] = eval_data["top1"]
        summary_data["top5"] = eval_data["top5"]
        summary_data["params"] = bench_data["params"]
        summary_data["flops"] = bench_data["flops"]
        summary_data["latency_ms"] = bench_data["latency_ms"]
        summary_data["model_size_mb"] = bench_data["model_size_mb"]
        summary_data["best_epoch"] = checkpoint_data["epoch"]
        from project15_kd.utils.io import set_json_file

        set_json_file(summary_path, summary_data)
    return {
        "run_path": str(run_path),
        "summary_data": summary_data,
        "config_data": get_yaml_data(get_config_path(run_path)),
        "eval_data": eval_data,
        "bench_data": bench_data,
        "checkpoint_data": checkpoint_data,
    }


def get_ce_map(root_dir, run_list):
    out_data = {}
    for run_name in run_list:
        run_data = get_run_data(root_dir, run_name)
        student_name = run_data["summary_data"]["student_model"]
        out_data[student_name] = run_data
    return out_data


def get_kd_map(root_dir, run_list):
    out_data = {}
    for run_name in run_list:
        run_data = get_run_data(root_dir, run_name)
        student_name = run_data["summary_data"]["student_model"]
        out_data[student_name] = run_data
    return out_data


def get_teacher_gap(teacher_top1, student_top1):
    return teacher_top1 - student_top1


def get_gap_closed(teacher_top1, ce_top1, kd_top1):
    gap_value = teacher_top1 - ce_top1
    if gap_value == 0:
        return 0.0
    return (kd_top1 - ce_top1) / gap_value * 100.0


def get_capacity_rows(root_dir, teacher_run, ce_runs, kd_runs):
    teacher_data = get_teacher_data(root_dir, teacher_run)
    teacher_top1 = teacher_data["summary_data"]["top1"]
    ce_map = get_ce_map(root_dir, ce_runs)
    kd_map = get_kd_map(root_dir, kd_runs)
    row_list = []
    for student_name in sorted(ce_map):
        ce_data = ce_map[student_name]["summary_data"]
        kd_data = kd_map[student_name]["summary_data"]
        row_list.append(
            {
                "student_model": student_name,
                "ce_top1": ce_data["top1"],
                "kd_top1": kd_data["top1"],
                "kd_gain": kd_data["top1"] - ce_data["top1"],
                "teacher_gap_ce": get_teacher_gap(teacher_top1, ce_data["top1"]),
                "teacher_gap_kd": get_teacher_gap(teacher_top1, kd_data["top1"]),
                "gap_closed_pct": get_gap_closed(teacher_top1, ce_data["top1"], kd_data["top1"]),
                "params": ce_data["params"],
                "flops": ce_data["flops"],
                "latency_ms": ce_data["latency_ms"],
                "model_size_mb": ce_data["model_size_mb"],
                "ce_run_path": ce_data["run_path"],
                "kd_run_path": kd_data["run_path"],
            }
        )
    return teacher_data, row_list


def get_temperature_rows(root_dir, teacher_run, ce_runs, kd_runs):
    teacher_data = get_teacher_data(root_dir, teacher_run)
    teacher_top1 = teacher_data["summary_data"]["top1"]
    ce_map = get_ce_map(root_dir, ce_runs)
    row_list = []
    for run_name in kd_runs:
        run_path = get_run_path(root_dir, run_name)
        if not run_path.exists():
            continue
        if (run_path / "summary.json").exists():
            summary_path_list = [run_path / "summary.json"]
        else:
            summary_path_list = sorted(run_path.glob("*/summary.json"))
        for summary_path in summary_path_list:
            run_data = get_run_data(root_dir, str(summary_path.parent))
            summary_data = run_data["summary_data"]
            config_data = run_data["config_data"]
            history_path = summary_path.parent / "artifacts" / "history.json"
            history_data = get_json_data(history_path)
            student_name = summary_data["student_model"]
            ce_top1 = ce_map[student_name]["summary_data"]["top1"]
            last_row = history_data["rows"][-1] if history_data["rows"] else {}
            row_list.append(
                {
                    "student_model": student_name,
                    "temperature": config_data["distill"]["temperature"],
                    "kd_top1": summary_data["top1"],
                    "ce_top1": ce_top1,
                    "gain": summary_data["top1"] - ce_top1,
                    "teacher_gap": get_teacher_gap(teacher_top1, summary_data["top1"]),
                    "ce_loss": last_row.get("ce_loss", ""),
                    "kl_loss": last_row.get("kl_loss", ""),
                    "run_path": summary_data["run_path"],
                }
            )
    return teacher_data, sorted(row_list, key=lambda row: (row["student_model"], row["temperature"]))
