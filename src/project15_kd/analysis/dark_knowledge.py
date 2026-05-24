from pathlib import Path
from copy import deepcopy
import torch

from project15_kd.data.loaders import get_test_loader
from project15_kd.models.factory import get_model
from project15_kd.training.checkpoints import get_checkpoint_data
from project15_kd.training.engine import get_device
from project15_kd.utils.io import get_yaml_data, set_json_file


def get_resolved_run_path(run_path):
    base_path = Path(run_path)
    if (base_path / "summary.json").exists():
        return base_path
    run_dir_list = sorted(path for path in base_path.iterdir() if path.is_dir()) if base_path.exists() else []
    for subdir in reversed(run_dir_list):
        if (subdir / "summary.json").exists():
            return subdir
    return base_path


def get_model_data(run_path):
    run_path = get_resolved_run_path(run_path)
    config_path = Path(run_path) / "config_snapshot.yaml"
    checkpoint_path = Path(run_path) / "checkpoints" / "best.pt"
    config_data = get_yaml_data(config_path)
    model = get_model(config_data)
    checkpoint_data = get_checkpoint_data(checkpoint_path)
    model.load_state_dict(checkpoint_data["model_state"])
    return config_data, model


def get_output_data(root_dir, run_path):
    run_path = get_resolved_run_path(run_path)
    config_data, model = get_model_data(run_path)
    config_data = deepcopy(config_data)
    config_data["runtime"]["num_workers"] = 0
    device = get_device(config_data)
    model = model.to(device)
    loader = get_test_loader(config_data, root_dir)
    prob_list = []
    logit_list = []
    pred_list = []
    label_list = []
    top5_idx_list = []
    top5_prob_list = []
    model.eval()
    with torch.no_grad():
        for image, target in loader:
            image = image.to(device)
            logits = model(image)
            probs = torch.softmax(logits, dim=1)
            top5_prob, top5_idx = probs.topk(5, dim=1)
            pred = probs.argmax(dim=1)
            logit_list.append(logits.cpu())
            prob_list.append(probs.cpu())
            pred_list.append(pred.cpu())
            label_list.append(target.cpu())
            top5_idx_list.append(top5_idx.cpu())
            top5_prob_list.append(top5_prob.cpu())
    out_data = {
        "labels": torch.cat(label_list, dim=0),
        "preds": torch.cat(pred_list, dim=0),
        "logits": torch.cat(logit_list, dim=0),
        "probs": torch.cat(prob_list, dim=0),
        "top5_idx": torch.cat(top5_idx_list, dim=0),
        "top5_prob": torch.cat(top5_prob_list, dim=0),
        "config_data": config_data,
    }
    return out_data


def get_confusion_matrix(labels, preds, class_count):
    matrix = torch.zeros(class_count, class_count, dtype=torch.int64)
    for label, pred in zip(labels, preds):
        matrix[int(label), int(pred)] += 1
    return matrix.tolist()


def get_per_class_accuracy(labels, preds, class_count):
    row_list = []
    for class_id in range(class_count):
        class_mask = labels == class_id
        total_count = int(class_mask.sum().item())
        if total_count == 0:
            acc_value = 0.0
        else:
            correct_count = int((preds[class_mask] == labels[class_mask]).sum().item())
            acc_value = correct_count / total_count * 100.0
        row_list.append(
            {
                "class_id": class_id,
                "count": total_count,
                "accuracy": acc_value,
            }
        )
    return row_list


def get_agreement_rate(left_preds, right_preds):
    return float((left_preds == right_preds).float().mean().item() * 100.0)


def get_confidence_summary(probs, labels, preds):
    max_prob = probs.max(dim=1).values
    correct_mask = preds == labels
    wrong_mask = preds != labels
    out_data = {
        "avg_max_prob": float(max_prob.mean().item()),
        "avg_entropy": float((-(probs * probs.clamp_min(1e-12).log()).sum(dim=1)).mean().item()),
        "avg_correct_max_prob": 0.0,
        "avg_wrong_max_prob": 0.0,
    }
    if int(correct_mask.sum().item()) > 0:
        out_data["avg_correct_max_prob"] = float(max_prob[correct_mask].mean().item())
    if int(wrong_mask.sum().item()) > 0:
        out_data["avg_wrong_max_prob"] = float(max_prob[wrong_mask].mean().item())
    return out_data


def get_top5_rows(labels, teacher_data, ce_data, kd_data, sample_count):
    row_list = []
    kd_correct = kd_data["preds"] == labels
    ce_wrong = ce_data["preds"] != labels
    select_idx = torch.nonzero(kd_correct & ce_wrong).view(-1)
    if len(select_idx) == 0:
        select_idx = torch.arange(min(sample_count, labels.size(0)))
    for idx in select_idx[:sample_count]:
        idx_value = int(idx.item())
        row_list.append(
            {
                "sample_id": idx_value,
                "true_label": int(labels[idx_value].item()),
                "teacher_top5_idx": teacher_data["top5_idx"][idx_value].tolist(),
                "teacher_top5_prob": teacher_data["top5_prob"][idx_value].tolist(),
                "ce_top5_idx": ce_data["top5_idx"][idx_value].tolist(),
                "ce_top5_prob": ce_data["top5_prob"][idx_value].tolist(),
                "kd_top5_idx": kd_data["top5_idx"][idx_value].tolist(),
                "kd_top5_prob": kd_data["top5_prob"][idx_value].tolist(),
                "ce_pred": int(ce_data["preds"][idx_value].item()),
                "kd_pred": int(kd_data["preds"][idx_value].item()),
            }
        )
    return row_list


def set_output_tensor(path, tensor_data):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    torch.save(tensor_data, path)


def get_dark_knowledge_data(root_dir, teacher_run, ce_runs, kd_runs, sample_count):
    teacher_data = get_output_data(root_dir, teacher_run)
    out_data = {}
    for ce_run, kd_run in zip(ce_runs, kd_runs):
        ce_data = get_output_data(root_dir, ce_run)
        kd_data = get_output_data(root_dir, kd_run)
        student_name = ce_data["config_data"]["student"]["name"]
        class_count = int(teacher_data["config_data"]["data"]["num_classes"])
        labels = teacher_data["labels"]
        out_data[student_name] = {
            "teacher_confusion": get_confusion_matrix(labels, teacher_data["preds"], class_count),
            "ce_confusion": get_confusion_matrix(labels, ce_data["preds"], class_count),
            "kd_confusion": get_confusion_matrix(labels, kd_data["preds"], class_count),
            "teacher_per_class": get_per_class_accuracy(labels, teacher_data["preds"], class_count),
            "ce_per_class": get_per_class_accuracy(labels, ce_data["preds"], class_count),
            "kd_per_class": get_per_class_accuracy(labels, kd_data["preds"], class_count),
            "teacher_ce_agreement": get_agreement_rate(teacher_data["preds"], ce_data["preds"]),
            "teacher_kd_agreement": get_agreement_rate(teacher_data["preds"], kd_data["preds"]),
            "teacher_confidence": get_confidence_summary(teacher_data["probs"], labels, teacher_data["preds"]),
            "ce_confidence": get_confidence_summary(ce_data["probs"], labels, ce_data["preds"]),
            "kd_confidence": get_confidence_summary(kd_data["probs"], labels, kd_data["preds"]),
            "top5_examples": get_top5_rows(labels, teacher_data, ce_data, kd_data, sample_count),
            "teacher_logits": teacher_data["logits"],
            "ce_logits": ce_data["logits"],
            "kd_logits": kd_data["logits"],
            "teacher_probs": teacher_data["probs"],
            "ce_probs": ce_data["probs"],
            "kd_probs": kd_data["probs"],
        }
    return out_data


def set_dark_knowledge_student_files(student_dir, student_data):
    set_json_file(student_dir / "teacher_confusion.json", student_data["teacher_confusion"])
    set_json_file(student_dir / "ce_confusion.json", student_data["ce_confusion"])
    set_json_file(student_dir / "kd_confusion.json", student_data["kd_confusion"])
    set_json_file(student_dir / "teacher_per_class.json", student_data["teacher_per_class"])
    set_json_file(student_dir / "ce_per_class.json", student_data["ce_per_class"])
    set_json_file(student_dir / "kd_per_class.json", student_data["kd_per_class"])
    set_json_file(
        student_dir / "agreement_and_confidence.json",
        {
            "teacher_ce_agreement": student_data["teacher_ce_agreement"],
            "teacher_kd_agreement": student_data["teacher_kd_agreement"],
            "teacher_confidence": student_data["teacher_confidence"],
            "ce_confidence": student_data["ce_confidence"],
            "kd_confidence": student_data["kd_confidence"],
        },
    )
    set_json_file(student_dir / "top5_examples.json", student_data["top5_examples"])
    set_output_tensor(student_dir / "teacher_logits.pt", student_data["teacher_logits"])
    set_output_tensor(student_dir / "ce_logits.pt", student_data["ce_logits"])
    set_output_tensor(student_dir / "kd_logits.pt", student_data["kd_logits"])
    set_output_tensor(student_dir / "teacher_probs.pt", student_data["teacher_probs"])
    set_output_tensor(student_dir / "ce_probs.pt", student_data["ce_probs"])
    set_output_tensor(student_dir / "kd_probs.pt", student_data["kd_probs"])


def set_dark_knowledge_files(run_dir, dark_data):
    run_path = Path(run_dir)
    for student_name, student_data in dark_data.items():
        set_dark_knowledge_student_files(run_path / "artifacts" / student_name, student_data)
