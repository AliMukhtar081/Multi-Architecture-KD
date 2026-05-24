from datetime import datetime
from pathlib import Path


def get_now_name():
    return datetime.now().strftime("%Y%m%d-%H%M%S")


def get_output_root(config_data, root_dir):
    output_root = config_data["runtime"]["output_root"]
    output_path = Path(output_root)
    if output_path.is_absolute():
        return output_path
    return Path(root_dir) / output_path


def get_run_name_data(config_data, root_dir):
    run_time = get_now_name()
    stage_name = config_data["experiment"]["stage"]
    family_name = config_data["experiment"]["family"]
    variant_name = config_data["experiment"]["variant"]
    seed_value = int(config_data["runtime"]["seed"])
    output_root = get_output_root(config_data, root_dir)
    run_dir = output_root / stage_name / family_name / variant_name / f"seed_{seed_value:02d}" / run_time
    return {
        "run_time": run_time,
        "stage_name": stage_name,
        "family_name": family_name,
        "variant_name": variant_name,
        "seed_name": f"seed_{seed_value:02d}",
        "run_dir": run_dir,
        "logs_dir": run_dir / "logs",
        "plots_dir": run_dir / "plots",
        "artifacts_dir": run_dir / "artifacts",
        "benchmarks_dir": run_dir / "benchmarks",
        "predictions_dir": run_dir / "predictions",
        "checkpoints_dir": run_dir / "checkpoints",
    }


def get_run_id(config_data, run_name_data):
    name = config_data["experiment"]["name"]
    seed_value = int(config_data["runtime"]["seed"])
    run_time = run_name_data["run_time"]
    return f"{name}_seed{seed_value:02d}_{run_time}"
