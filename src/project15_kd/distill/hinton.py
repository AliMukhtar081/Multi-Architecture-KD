import torch
import torch.nn.functional as F


def get_hinton_loss_data(student_logits, teacher_logits, target, alpha, temperature):
    ce_loss = F.cross_entropy(student_logits, target)
    student_log_prob = F.log_softmax(student_logits / temperature, dim=1)
    teacher_prob = F.softmax(teacher_logits / temperature, dim=1)
    kl_loss = F.kl_div(student_log_prob, teacher_prob, reduction="batchmean")
    total_loss = (1.0 - alpha) * ce_loss + alpha * (temperature ** 2) * kl_loss
    return {
        "loss": total_loss,
        "ce_loss": ce_loss,
        "kl_loss": kl_loss,
    }
