import torch

from project15_kd.distill.feature import get_feature_loss_data
from project15_kd.distill.hinton import get_hinton_loss_data
from project15_kd.distill.rsd import get_rsd_loss_data
from project15_kd.models.factory import get_feature_tensor, get_model_output_data
from project15_kd.training.metrics import get_metric_data


def get_device(config_data):
    device_name = config_data["runtime"]["device"]
    if device_name == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return torch.device(device_name)


def get_train_epoch_data(model, loader, loss_fn, optimizer, device, logger=None, log_every=0, epoch=0):
    model.train()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_batches = 0
    batch_count = len(loader)
    for batch_index, (image, target) in enumerate(loader, start=1):
        image = image.to(device)
        target = target.to(device)
        optimizer.zero_grad()
        logits = model(image)
        loss = loss_fn(logits, target)
        loss.backward()
        optimizer.step()
        metric_data = get_metric_data(logits, target)
        total_loss += float(loss.item())
        total_top1 += metric_data["top1"]
        total_top5 += metric_data["top5"]
        total_batches += 1
        if logger is not None and log_every > 0 and (batch_index % log_every == 0 or batch_index == batch_count):
            logger.info(
                "epoch=%s batch=%s/%s train_loss=%.4f train_top1=%.2f train_top5=%.2f",
                epoch,
                batch_index,
                batch_count,
                float(loss.item()),
                metric_data["top1"],
                metric_data["top5"],
            )
    return {
        "train_loss": total_loss / total_batches,
        "train_top1": total_top1 / total_batches,
        "train_top5": total_top5 / total_batches,
    }


def get_eval_epoch_data(model, loader, loss_fn, device):
    model.eval()
    total_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_batches = 0
    with torch.no_grad():
        for image, target in loader:
            image = image.to(device)
            target = target.to(device)
            logits = model(image)
            loss = loss_fn(logits, target)
            metric_data = get_metric_data(logits, target)
            total_loss += float(loss.item())
            total_top1 += metric_data["top1"]
            total_top5 += metric_data["top5"]
            total_batches += 1
    return {
        "val_loss": total_loss / total_batches,
        "top1": total_top1 / total_batches,
        "top5": total_top5 / total_batches,
    }


def get_kd_train_epoch_data(
    student_model,
    teacher_model,
    loader,
    optimizer,
    device,
    alpha,
    temperature,
    logger=None,
    log_every=0,
    epoch=0,
):
    student_model.train()
    teacher_model.eval()
    total_loss = 0.0
    total_ce_loss = 0.0
    total_kl_loss = 0.0
    total_top1 = 0.0
    total_top5 = 0.0
    total_batches = 0
    batch_count = len(loader)
    for batch_index, (image, target) in enumerate(loader, start=1):
        image = image.to(device)
        target = target.to(device)
        optimizer.zero_grad()
        student_logits = student_model(image)
        with torch.no_grad():
            teacher_logits = teacher_model(image)
        loss_data = get_hinton_loss_data(student_logits, teacher_logits, target, alpha, temperature)
        loss_data["loss"].backward()
        optimizer.step()
        metric_data = get_metric_data(student_logits, target)
        total_loss += float(loss_data["loss"].item())
        total_ce_loss += float(loss_data["ce_loss"].item())
        total_kl_loss += float(loss_data["kl_loss"].item())
        total_top1 += metric_data["top1"]
        total_top5 += metric_data["top5"]
        total_batches += 1
        if logger is not None and log_every > 0 and (batch_index % log_every == 0 or batch_index == batch_count):
            logger.info(
                "epoch=%s batch=%s/%s train_loss=%.4f ce_loss=%.4f kl_loss=%.4f train_top1=%.2f train_top5=%.2f",
                epoch,
                batch_index,
                batch_count,
                float(loss_data["loss"].item()),
                float(loss_data["ce_loss"].item()),
                float(loss_data["kl_loss"].item()),
                metric_data["top1"],
                metric_data["top5"],
            )
    return {
        "train_loss": total_loss / total_batches,
        "ce_loss": total_ce_loss / total_batches,
        "kl_loss": total_kl_loss / total_batches,
        "train_top1": total_top1 / total_batches,
        "train_top5": total_top5 / total_batches,
    }


def get_advanced_kd_train_epoch_data(
    student_model,
    teacher_model,
    aux_module,
    loader,
    optimizer,
    device,
    distill_data,
    logger=None,
    log_every=0,
    epoch=0,
):
    student_model.train()
    teacher_model.eval()
    aux_module.train()
    signal_type = distill_data["signal_type"]
    total_map = {
        "train_loss": 0.0,
        "ce_loss": 0.0,
        "kl_loss": 0.0,
        "feature_loss": 0.0,
        "embedding_loss": 0.0,
        "train_top1": 0.0,
        "train_top5": 0.0,
    }
    total_batches = 0
    batch_count = len(loader)
    for batch_index, (image, target) in enumerate(loader, start=1):
        image = image.to(device)
        target = target.to(device)
        optimizer.zero_grad()
        student_output = get_model_output_data(student_model, image)
        with torch.no_grad():
            teacher_output = get_model_output_data(teacher_model, image)
        student_logits = student_output["logits"]
        teacher_logits = teacher_output["logits"]
        total_loss = torch.tensor(0.0, device=device)
        if signal_type in {"logits", "logit_plus_feature", "logit_plus_rsd"}:
            hinton_data = get_hinton_loss_data(
                student_logits,
                teacher_logits,
                target,
                float(distill_data["alpha"]),
                float(distill_data["temperature"]),
            )
            total_loss = total_loss + hinton_data["loss"]
            total_map["ce_loss"] += float(hinton_data["ce_loss"].item())
            total_map["kl_loss"] += float(hinton_data["kl_loss"].item())
        if signal_type in {"feature_only", "logit_plus_feature"}:
            student_feature = get_feature_tensor(student_output, distill_data["student_layer"])
            teacher_feature = get_feature_tensor(teacher_output, distill_data["teacher_layer"])
            feature_data = get_feature_loss_data(student_feature, teacher_feature, aux_module, distill_data)
            feature_weight = float(distill_data["feature_loss_weight"])
            total_loss = total_loss + feature_weight * feature_data["feature_loss"]
            total_map["feature_loss"] += float(feature_data["feature_loss"].item())
        if signal_type == "logit_plus_rsd":
            student_feature = get_feature_tensor(student_output, distill_data["student_layer"])
            teacher_feature = get_feature_tensor(teacher_output, distill_data["teacher_layer"])
            rsd_data = get_rsd_loss_data(student_feature, teacher_feature, aux_module, distill_data)
            embed_weight = float(distill_data["embedding_loss_weight"])
            total_loss = total_loss + embed_weight * rsd_data["embedding_loss"]
            total_map["embedding_loss"] += float(rsd_data["embedding_loss"].item())
        total_loss.backward()
        optimizer.step()
        metric_data = get_metric_data(student_logits, target)
        total_map["train_loss"] += float(total_loss.item())
        total_map["train_top1"] += metric_data["top1"]
        total_map["train_top5"] += metric_data["top5"]
        total_batches += 1
        if logger is not None and log_every > 0 and (batch_index % log_every == 0 or batch_index == batch_count):
            logger.info(
                "epoch=%s batch=%s/%s train_loss=%.4f ce_loss=%.4f kl_loss=%.4f feature_loss=%.4f embedding_loss=%.4f train_top1=%.2f train_top5=%.2f",
                epoch,
                batch_index,
                batch_count,
                float(total_loss.item()),
                total_map["ce_loss"] / total_batches,
                total_map["kl_loss"] / total_batches,
                total_map["feature_loss"] / total_batches,
                total_map["embedding_loss"] / total_batches,
                metric_data["top1"],
                metric_data["top5"],
            )
    out_data = {
        "train_loss": total_map["train_loss"] / total_batches,
        "train_top1": total_map["train_top1"] / total_batches,
        "train_top5": total_map["train_top5"] / total_batches,
    }
    if signal_type in {"logits", "logit_plus_feature", "logit_plus_rsd"}:
        out_data["ce_loss"] = total_map["ce_loss"] / total_batches
        out_data["kl_loss"] = total_map["kl_loss"] / total_batches
    if signal_type in {"feature_only", "logit_plus_feature"}:
        out_data["feature_loss"] = total_map["feature_loss"] / total_batches
    if signal_type == "logit_plus_rsd":
        out_data["embedding_loss"] = total_map["embedding_loss"] / total_batches
    return out_data


def get_history_row(epoch, train_data, val_data, optimizer):
    row = {
        "epoch": epoch,
        "lr": optimizer.param_groups[0]["lr"],
        "train_loss": train_data["train_loss"],
        "train_top1": train_data["train_top1"],
        "train_top5": train_data["train_top5"],
        "val_loss": val_data["val_loss"],
        "top1": val_data["top1"],
        "top5": val_data["top5"],
    }
    for key in ("ce_loss", "kl_loss", "feature_loss", "embedding_loss"):
        if key in train_data:
            row[key] = train_data[key]
    return row
