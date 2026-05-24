from pathlib import Path
import argparse
import sys
import torch

ROOT_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = ROOT_DIR / "src"

if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from project15_kd.data.loaders import get_test_loader, get_train_loader
from project15_kd.distill.feature import build_feature_projector
from project15_kd.distill.rsd import build_embedding_projector
from project15_kd.evaluation.benchmark import get_benchmark_data
from project15_kd.models.factory import get_feature_tensor, get_model, get_model_output_data, get_teacher_model
from project15_kd.models.profiling import get_model_size_mb, get_param_count
from project15_kd.training.checkpoints import get_checkpoint_data, set_checkpoint_file
from project15_kd.training.engine import (
    get_advanced_kd_train_epoch_data,
    get_device,
    get_eval_epoch_data,
    get_history_row,
    get_kd_train_epoch_data,
    get_train_epoch_data,
)
from project15_kd.training.losses import get_ce_loss
from project15_kd.training.optimizer import get_optimizer
from project15_kd.training.scheduler import get_scheduler
from project15_kd.utils.config import get_config_data
from project15_kd.utils.io import set_csv_rows, set_dir, set_json_file, set_text_file, set_yaml_file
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


def get_summary_data(config_data, run_name_data, dry_run):
    run_id = get_run_id(config_data, run_name_data)
    data_config = config_data["data"]
    distill_data = config_data.get("distill", {})
    return {
        "run_id": run_id,
        "status": "dry_run" if dry_run else "ready",
        "stage": config_data["experiment"]["stage"],
        "experiment_name": config_data["experiment"]["name"],
        "train_mode": config_data["experiment"]["train_mode"],
        "dataset": data_config["name"],
        "teacher_model": config_data.get("teacher", {}).get("name", ""),
        "student_model": config_data.get("student", {}).get("name", ""),
        "top1": "",
        "top5": "",
        "teacher_gap": "",
        "gap_closed_pct": "",
        "params": "",
        "flops": "",
        "latency_ms": "",
        "model_size_mb": "",
        "best_epoch": "",
        "input_size": data_config.get("image_size", ""),
        "resize_policy": data_config.get("resize_mode", "none"),
        "signal_type": distill_data.get("signal_type", ""),
        "feature_loss": distill_data.get("feature_loss_type", ""),
        "feature_layer": distill_data.get("student_layer", ""),
        "embedding_alignment": distill_data.get("embedding_loss_type", ""),
        "training_overhead_mb": "",
        "extra_train_params": "",
        "compression_method": config_data.get("compression", {}).get("name", ""),
        "run_path": str(run_name_data["run_dir"]),
    }


def get_checkpoint_state(model, optimizer, scheduler, epoch, best_top1):
    return {
        "model_state": model.state_dict(),
        "optimizer_state": optimizer.state_dict(),
        "scheduler_state": scheduler.state_dict(),
        "epoch": epoch,
        "best_top1": best_top1,
    }


def get_checkpoint_path(checkpoint_name):
    checkpoint_path = Path(checkpoint_name)
    if checkpoint_path.is_absolute():
        return checkpoint_path
    return ROOT_DIR / checkpoint_path


def get_teacher_data(config_data, device):
    teacher_path = config_data["distill"]["teacher_checkpoint"]
    teacher_model = get_teacher_model(config_data)
    state_data = get_checkpoint_data(get_checkpoint_path(teacher_path))
    teacher_model.load_state_dict(state_data["model_state"])
    teacher_model = teacher_model.to(device)
    teacher_model.eval()
    return teacher_model


def get_aux_module(model, teacher_model, train_loader, device, config_data):
    train_mode = config_data["experiment"]["train_mode"]

    def get_no_aux():
        return None

    def get_distill_features():
        sample_image, _ = next(iter(train_loader))
        sample_image = sample_image.to(device)
        with torch.no_grad():
            student_output = get_model_output_data(model, sample_image)
            teacher_output = get_model_output_data(teacher_model, sample_image)
        distill_data = config_data["distill"]
        student_feature = get_feature_tensor(student_output, distill_data["student_layer"])
        teacher_feature = get_feature_tensor(teacher_output, distill_data["teacher_layer"])
        return student_feature, teacher_feature, distill_data

    def get_feature_aux():
        student_feature, teacher_feature, distill_data = get_distill_features()
        return build_feature_projector(student_feature, teacher_feature, distill_data).to(device)

    def get_embedding_aux():
        student_feature, teacher_feature, distill_data = get_distill_features()
        return build_embedding_projector(student_feature, teacher_feature, distill_data).to(device)

    aux_builder_map = {
        "student_feature_kd": get_feature_aux,
        "student_rsd_kd": get_embedding_aux,
    }
    return aux_builder_map.get(train_mode, get_no_aux)()


def get_epoch_log_fields(row):
    field_list = [
        f"epoch={row['epoch']}",
        f"train_loss={row['train_loss']:.4f}",
        f"val_loss={row['val_loss']:.4f}",
        f"top1={row['top1']:.2f}",
        f"top5={row['top5']:.2f}",
    ]
    for key in ("ce_loss", "kl_loss", "feature_loss", "embedding_loss"):
        if key in row:
            field_list.insert(2, f"{key}={row[key]:.4f}")
    return " ".join(field_list)


def main():
    arg_data = get_arg_data()
    config_data = get_config_data(arg_data.config)
    if arg_data.output_root:
        config_data["runtime"]["output_root"] = arg_data.output_root
    set_seed(int(config_data["runtime"]["seed"]))
    run_name_data = get_run_name_data(config_data, ROOT_DIR)
    set_run_dirs(run_name_data)
    log_file = run_name_data["logs_dir"] / "train.log"
    logger = get_logger("train", log_file)
    logger.info("run_dir=%s", run_name_data["run_dir"])
    set_yaml_file(run_name_data["run_dir"] / "config_snapshot.yaml", config_data)
    summary_data = get_summary_data(config_data, run_name_data, arg_data.dry_run)
    set_json_file(run_name_data["run_dir"] / "summary.json", summary_data)
    set_csv_rows(run_name_data["run_dir"] / "metrics.csv", [], ["epoch", "train_loss", "val_loss", "top1"])
    set_json_file(run_name_data["artifacts_dir"] / "history.json", {"rows": []})
    set_json_file(run_name_data["benchmarks_dir"] / "latency.json", {})
    set_text_file(run_name_data["predictions_dir"] / "README.txt", "")
    if arg_data.dry_run:
        set_registry_row(ROOT_DIR, config_data, summary_data)
        logger.info("status=dry_run")
        return
    model = get_model(config_data)
    device = get_device(config_data)
    model = model.to(device)
    teacher_model = None
    train_mode = config_data["experiment"]["train_mode"]
    if train_mode in {"student_kd", "student_feature_kd", "student_rsd_kd"}:
        teacher_model = get_teacher_data(config_data, device)
    train_loader = get_train_loader(config_data, ROOT_DIR)
    test_loader = get_test_loader(config_data, ROOT_DIR)
    aux_module = get_aux_module(model, teacher_model, train_loader, device, config_data)
    trainable_list = [model]
    if aux_module is not None:
        trainable_list.append(aux_module)
        summary_data["extra_train_params"] = get_param_count(aux_module)
        summary_data["training_overhead_mb"] = get_model_size_mb(aux_module)
    logger.info("device=%s", device)
    logger.info("train_batches=%s test_batches=%s", len(train_loader), len(test_loader))
    loss_fn = get_ce_loss()
    optimizer = get_optimizer(trainable_list, config_data)
    scheduler = get_scheduler(optimizer, config_data)
    history_list = []
    best_top1 = -1.0
    best_epoch = 0
    best_top5 = 0.0
    log_every = int(config_data["logging"]["log_every"])
    for epoch in range(1, int(config_data["trainer"]["epochs"]) + 1):
        logger.info("epoch=%s start", epoch)
        if train_mode == "student_kd":
            train_data = get_kd_train_epoch_data(
                model,
                teacher_model,
                train_loader,
                optimizer,
                device,
                float(config_data["distill"]["alpha"]),
                float(config_data["distill"]["temperature"]),
                logger=logger,
                log_every=log_every,
                epoch=epoch,
            )
        elif train_mode in {"student_feature_kd", "student_rsd_kd"}:
            train_data = get_advanced_kd_train_epoch_data(
                model,
                teacher_model,
                aux_module,
                train_loader,
                optimizer,
                device,
                config_data["distill"],
                logger=logger,
                log_every=log_every,
                epoch=epoch,
            )
        else:
            train_data = get_train_epoch_data(
                model,
                train_loader,
                loss_fn,
                optimizer,
                device,
                logger=logger,
                log_every=log_every,
                epoch=epoch,
            )
        val_data = get_eval_epoch_data(model, test_loader, loss_fn, device)
        row = get_history_row(epoch, train_data, val_data, optimizer)
        history_list.append(row)
        logger.info(get_epoch_log_fields(row))
        if row["top1"] > best_top1:
            best_top1 = row["top1"]
            best_top5 = row["top5"]
            best_epoch = epoch
            best_state = get_checkpoint_state(model, optimizer, scheduler, epoch, best_top1)
            set_checkpoint_file(run_name_data["checkpoints_dir"] / "best.pt", best_state)
        scheduler.step()
    last_state = get_checkpoint_state(model, optimizer, scheduler, epoch, best_top1)
    set_checkpoint_file(run_name_data["checkpoints_dir"] / "last.pt", last_state)
    bench_data = get_benchmark_data(model, config_data, device)
    summary_data.update(
        {
            "status": "done",
            "top1": best_top1,
            "top5": best_top5,
            "params": bench_data["params"],
            "flops": bench_data["flops"],
            "latency_ms": bench_data["latency_ms"],
            "model_size_mb": bench_data["model_size_mb"],
            "best_epoch": best_epoch,
        }
    )
    set_json_file(run_name_data["run_dir"] / "summary.json", summary_data)
    set_csv_rows(
        run_name_data["run_dir"] / "metrics.csv",
        history_list,
        list(history_list[0].keys()),
    )
    set_json_file(run_name_data["artifacts_dir"] / "history.json", {"rows": history_list})
    set_json_file(run_name_data["benchmarks_dir"] / "latency.json", bench_data)
    set_registry_row(ROOT_DIR, config_data, summary_data)
    logger.info("status=done")


if __name__ == "__main__":
    main()
