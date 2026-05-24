from torch import nn
import torch.nn.functional as F

from project15_kd.models.factory import get_flat_feature


class EmbeddingProjector(nn.Module):
    def __init__(self, student_dim, teacher_dim, projector_dim):
        super().__init__()
        self.student_proj = nn.Linear(student_dim, projector_dim)
        self.teacher_proj = nn.Linear(teacher_dim, projector_dim)

    def forward(self, student_feature, teacher_feature):
        student_embed = self.student_proj(get_flat_feature(student_feature))
        teacher_embed = self.teacher_proj(get_flat_feature(teacher_feature))
        return student_embed, teacher_embed


def build_embedding_projector(student_feature, teacher_feature, config_data):
    student_dim = int(get_flat_feature(student_feature).size(1))
    teacher_dim = int(get_flat_feature(teacher_feature).size(1))
    projector_dim = int(config_data.get("projector_dim", max(student_dim, teacher_dim)))
    return EmbeddingProjector(student_dim, teacher_dim, projector_dim)


def get_embedding_loss(student_embed, teacher_embed, loss_name):
    student_embed = F.normalize(student_embed, dim=1)
    teacher_embed = F.normalize(teacher_embed, dim=1)
    loss_map = {
        "cosine": lambda: 1.0 - F.cosine_similarity(student_embed, teacher_embed, dim=1).mean(),
        "mse": lambda: F.mse_loss(student_embed, teacher_embed),
        "smooth_l1": lambda: F.smooth_l1_loss(student_embed, teacher_embed),
    }
    return loss_map[loss_name]()


def get_rsd_loss_data(student_feature, teacher_feature, projector, config_data):
    loss_name = config_data["embedding_loss_type"]
    student_embed, teacher_embed = projector(student_feature, teacher_feature)
    embedding_loss = get_embedding_loss(student_embed, teacher_embed, loss_name)
    return {
        "embedding_loss": embedding_loss,
        "student_embed": student_embed,
        "teacher_embed": teacher_embed,
    }
