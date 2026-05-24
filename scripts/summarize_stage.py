from pathlib import Path
import argparse
import sys

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project15_kd.analysis.dark_knowledge import get_dark_knowledge_data, set_dark_knowledge_files
from project15_kd.analysis.signal_transfer import get_compression_rows, get_signal_transfer_rows
from project15_kd.analysis.tables import get_capacity_rows, get_teacher_data, get_temperature_rows
from project15_kd.utils.config import get_config_data
from project15_kd.utils.io import set_csv_rows, set_dir, set_json_file, set_text_file, set_yaml_file
from project15_kd.utils.logging import get_logger
from project15_kd.utils.registry import set_registry_row
from project15_kd.utils.reproducibility import set_seed
from project15_kd.utils.run_naming import get_run_id, get_run_name_data


def get_arg_data():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config")
    parser.add_argument("--output-root", default="")
    return parser.parse_args()


def set_run_dirs(run_name_data):
    for key, path in run_name_data.items():
        if key.endswith("_dir"):
            set_dir(path)


def get_stage_out_data(config_data, run_name_data, dataset_name, teacher_name="", teacher_summary=None):
    run_id = get_run_id(config_data, run_name_data)
    teacher_summary = teacher_summary or {}
    return {
        "run_id": run_id,
        "status": "done",
        "stage": config_data["experiment"]["stage"],
        "experiment_name": config_data["experiment"]["name"],
        "train_mode": config_data["experiment"]["train_mode"],
        "dataset": dataset_name,
        "teacher_model": teacher_name,
        "student_model": "",
        "top1": teacher_summary.get("top1", ""),
        "top5": teacher_summary.get("top5", ""),
        "teacher_gap": 0.0 if teacher_summary else "",
        "gap_closed_pct": 0.0 if teacher_summary else "",
        "params": teacher_summary.get("params", ""),
        "flops": teacher_summary.get("flops", ""),
        "latency_ms": teacher_summary.get("latency_ms", ""),
        "model_size_mb": teacher_summary.get("model_size_mb", ""),
        "best_epoch": teacher_summary.get("best_epoch", ""),
        "input_size": config_data["data"].get("image_size", ""),
        "resize_policy": config_data["data"].get("resize_mode", "none"),
        "signal_type": "",
        "feature_loss": "",
        "feature_layer": "",
        "embedding_alignment": "",
        "training_overhead_mb": "",
        "extra_train_params": "",
        "compression_method": "",
        "run_path": str(run_name_data["run_dir"]),
    }


def get_stage05_note(teacher_data, row_list):
    line_list = [
        f"teacher_model: {teacher_data['summary_data']['teacher_model']}",
        f"teacher_top1: {teacher_data['summary_data']['top1']}",
        "",
        "temperature_rows:",
    ]
    for row in row_list:
        line_list.append(
            f"{row['student_model']} | T={row['temperature']} | kd_top1={row['kd_top1']} | ce_top1={row['ce_top1']} | gain={row['gain']} | teacher_gap={row['teacher_gap']} | ce_loss={row['ce_loss']} | kl_loss={row['kl_loss']}"
        )
    return "\n".join(line_list) + "\n"


def get_stage06_note(teacher_data, row_list):
    line_list = [
        f"teacher_model: {teacher_data['summary_data']['teacher_model']}",
        f"teacher_top1: {teacher_data['summary_data']['top1']}",
        "",
        "capacity_rows:",
    ]
    for row in row_list:
        line_list.append(
            f"{row['student_model']} | ce_top1={row['ce_top1']} | kd_top1={row['kd_top1']} | kd_gain={row['kd_gain']} | teacher_gap_ce={row['teacher_gap_ce']} | teacher_gap_kd={row['teacher_gap_kd']} | gap_closed_pct={row['gap_closed_pct']} | params={row['params']} | flops={row['flops']} | latency_ms={row['latency_ms']}"
        )
    return "\n".join(line_list) + "\n"


def get_stage07_note(dark_data):
    line_list = ["dark_knowledge_summary:"]
    for student_name, student_data in dark_data.items():
        line_list.append(
            f"{student_name} | teacher_ce_agreement={student_data['teacher_ce_agreement']} | teacher_kd_agreement={student_data['teacher_kd_agreement']} | ce_avg_max_prob={student_data['ce_confidence']['avg_max_prob']} | kd_avg_max_prob={student_data['kd_confidence']['avg_max_prob']}"
        )
    return "\n".join(line_list) + "\n"


def get_signal_stage_note(title_name, teacher_data, row_list):
    line_list = [
        f"{title_name}:",
        f"teacher_model: {teacher_data['summary_data']['teacher_model']}",
        f"teacher_top1: {teacher_data['summary_data']['top1']}",
        "",
        "signal_rows:",
    ]
    for row in row_list:
        line_list.append(
            f"{row['student_model']} | signal={row['signal']} | accuracy={row['accuracy']} | gain_over_ce={row['gain_over_ce']} | gain_over_logit_kd={row['gain_over_logit_kd']} | teacher_gap={row['teacher_gap']} | extra_train_params={row['extra_train_params']} | training_overhead_mb={row['training_overhead_mb']}"
        )
    return "\n".join(line_list) + "\n"


def get_compression_stage_note(row_list):
    line_list = ["compression_summary:", "", "compression_rows:"]
    for row in row_list:
        line_list.append(
            f"{row['student_model']} | method={row['method']} | accuracy={row['accuracy']} | source_accuracy={row['source_accuracy']} | accuracy_drop={row['accuracy_drop']} | size_reduction_pct={row['size_reduction_pct']} | latency_ms={row['latency_ms']} | model_size_mb={row['model_size_mb']}"
        )
    return "\n".join(line_list) + "\n"


def set_stage05_files(root_dir, config_data, run_name_data):
    analysis_data = config_data["analysis"]
    teacher_data, row_list = get_temperature_rows(
        root_dir,
        analysis_data["teacher_run"],
        analysis_data["ce_runs"],
        analysis_data["kd_runs"],
    )
    out_data = get_stage_out_data(
        config_data,
        run_name_data,
        teacher_data["summary_data"]["dataset"],
        teacher_data["summary_data"]["teacher_model"],
        teacher_data["summary_data"],
    )
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    set_json_file(run_name_data["run_dir"] / "summary.json", out_data)
    set_csv_rows(
        run_name_data["artifacts_dir"] / "temperature_table.csv",
        row_list,
        ["student_model", "temperature", "kd_top1", "ce_top1", "gain", "teacher_gap", "ce_loss", "kl_loss", "run_path"],
    )
    set_json_file(run_name_data["artifacts_dir"] / "temperature_table.json", row_list)
    set_text_file(run_name_data["run_dir"] / "stage05_summary.txt", get_stage05_note(teacher_data, row_list))
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["item", "value"])
    set_registry_row(root_dir, config_data, out_data)


def set_stage06_files(root_dir, config_data, run_name_data):
    analysis_data = config_data["analysis"]
    teacher_data, row_list = get_capacity_rows(
        root_dir,
        analysis_data["teacher_run"],
        analysis_data["ce_runs"],
        analysis_data["kd_runs"],
    )
    out_data = get_stage_out_data(
        config_data,
        run_name_data,
        teacher_data["summary_data"]["dataset"],
        teacher_data["summary_data"]["teacher_model"],
        teacher_data["summary_data"],
    )
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    set_json_file(run_name_data["run_dir"] / "summary.json", out_data)
    set_csv_rows(
        run_name_data["artifacts_dir"] / "student_comparison.csv",
        row_list,
        [
            "student_model",
            "ce_top1",
            "kd_top1",
            "kd_gain",
            "teacher_gap_ce",
            "teacher_gap_kd",
            "gap_closed_pct",
            "params",
            "flops",
            "latency_ms",
            "model_size_mb",
            "ce_run_path",
            "kd_run_path",
        ],
    )
    set_json_file(run_name_data["artifacts_dir"] / "student_comparison.json", row_list)
    set_text_file(run_name_data["run_dir"] / "stage06_summary.txt", get_stage06_note(teacher_data, row_list))
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["item", "value"])
    set_registry_row(root_dir, config_data, out_data)


def set_stage07_files(root_dir, config_data, run_name_data):
    analysis_data = config_data["analysis"]
    dark_data = get_dark_knowledge_data(
        root_dir,
        analysis_data["teacher_run"],
        analysis_data["ce_runs"],
        analysis_data["kd_runs"],
        int(analysis_data["sample_count"]),
    )
    out_data = get_stage_out_data(
        config_data,
        run_name_data,
        config_data["data"]["name"],
        teacher_name="resnet110",
    )
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    set_json_file(run_name_data["run_dir"] / "summary.json", out_data)
    set_dark_knowledge_files(run_name_data["run_dir"], dark_data)
    set_text_file(run_name_data["run_dir"] / "stage07_summary.txt", get_stage07_note(dark_data))
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["item", "value"])
    set_registry_row(root_dir, config_data, out_data)


def set_stage08_files(root_dir, config_data, run_name_data):
    analysis_data = config_data["analysis"]
    teacher_data, row_list = get_signal_transfer_rows(
        root_dir,
        analysis_data["teacher_run"],
        analysis_data["ce_runs"],
        analysis_data["signal_runs"],
    )
    out_data = get_stage_out_data(
        config_data,
        run_name_data,
        teacher_data["summary_data"]["dataset"],
        teacher_data["summary_data"]["teacher_model"],
        teacher_data["summary_data"],
    )
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    set_json_file(run_name_data["run_dir"] / "summary.json", out_data)
    set_csv_rows(
        run_name_data["artifacts_dir"] / "signal_transfer_table.csv",
        row_list,
        [
            "student_model",
            "signal",
            "accuracy",
            "ce_top1",
            "gain_over_ce",
            "gain_over_logit_kd",
            "teacher_gap",
            "gap_closed_pct",
            "params",
            "flops",
            "latency_ms",
            "model_size_mb",
            "extra_train_params",
            "training_overhead_mb",
            "run_path",
        ],
    )
    set_json_file(run_name_data["artifacts_dir"] / "signal_transfer_table.json", row_list)
    set_text_file(
        run_name_data["run_dir"] / "stage08_summary.txt",
        get_signal_stage_note("feature_kd_summary", teacher_data, row_list),
    )
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["item", "value"])
    set_registry_row(root_dir, config_data, out_data)


def set_stage09_files(root_dir, config_data, run_name_data):
    analysis_data = config_data["analysis"]
    teacher_data, row_list = get_signal_transfer_rows(
        root_dir,
        analysis_data["teacher_run"],
        analysis_data["ce_runs"],
        analysis_data["signal_runs"],
    )
    out_data = get_stage_out_data(
        config_data,
        run_name_data,
        teacher_data["summary_data"]["dataset"],
        teacher_data["summary_data"]["teacher_model"],
        teacher_data["summary_data"],
    )
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    set_json_file(run_name_data["run_dir"] / "summary.json", out_data)
    set_csv_rows(
        run_name_data["artifacts_dir"] / "cross_architecture_table.csv",
        row_list,
        [
            "student_model",
            "signal",
            "accuracy",
            "ce_top1",
            "gain_over_ce",
            "gain_over_logit_kd",
            "teacher_gap",
            "gap_closed_pct",
            "params",
            "flops",
            "latency_ms",
            "model_size_mb",
            "extra_train_params",
            "training_overhead_mb",
            "run_path",
        ],
    )
    set_json_file(run_name_data["artifacts_dir"] / "cross_architecture_table.json", row_list)
    set_text_file(
        run_name_data["run_dir"] / "stage09_summary.txt",
        get_signal_stage_note("cross_architecture_summary", teacher_data, row_list),
    )
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["item", "value"])
    set_registry_row(root_dir, config_data, out_data)


def set_stage10_files(root_dir, config_data, run_name_data):
    analysis_data = config_data["analysis"]
    baseline_data, row_list = get_compression_rows(
        root_dir,
        analysis_data["baseline_run"],
        analysis_data["compression_runs"],
    )
    out_data = get_stage_out_data(
        config_data,
        run_name_data,
        baseline_data["summary_data"]["dataset"],
        baseline_data["summary_data"]["teacher_model"],
    )
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    set_json_file(run_name_data["run_dir"] / "summary.json", out_data)
    set_csv_rows(
        run_name_data["artifacts_dir"] / "compression_table.csv",
        row_list,
        [
            "student_model",
            "method",
            "accuracy",
            "source_accuracy",
            "accuracy_drop",
            "size_reduction_pct",
            "params",
            "flops",
            "latency_ms",
            "model_size_mb",
            "run_path",
        ],
    )
    set_json_file(run_name_data["artifacts_dir"] / "compression_table.json", row_list)
    set_text_file(run_name_data["run_dir"] / "stage10_summary.txt", get_compression_stage_note(row_list))
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["item", "value"])
    set_registry_row(root_dir, config_data, out_data)


def main():
    arg_data = get_arg_data()
    config_data = get_config_data(arg_data.config)
    if arg_data.output_root:
        config_data["runtime"]["output_root"] = arg_data.output_root
    set_seed(int(config_data["runtime"]["seed"]))
    run_name_data = get_run_name_data(config_data, ROOT_DIR)
    set_run_dirs(run_name_data)
    log_file = run_name_data["logs_dir"] / "summary.log"
    logger = get_logger("summarize_stage", log_file)
    logger.info("run_dir=%s", run_name_data["run_dir"])
    stage_name = config_data["experiment"]["stage"]
    stage_map = {
        "stage05_temperature": set_stage05_files,
        "stage06_capacity": set_stage06_files,
        "stage07_dark_knowledge": set_stage07_files,
        "stage08_feature_kd": set_stage08_files,
        "stage09_cross_architecture": set_stage09_files,
        "stage10_compression": set_stage10_files,
    }
    stage_map[stage_name](ROOT_DIR, config_data, run_name_data)
    logger.info("status=done")


if __name__ == "__main__":
    main()
