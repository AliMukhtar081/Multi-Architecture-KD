from torch import nn
import torch.nn.functional as F

from project15_kd.models.factory import get_flat_feature


def get_feature_dim(feature_tensor, pool_size):
    if feature_tensor.dim() == 4:
        return int(feature_tensor.size(1) * pool_size * pool_size)
    return int(feature_tensor.size(1))


def get_pooled_feature(feature_tensor, pool_size):
    if feature_tensor.dim() == 4:
        return F.adaptive_avg_pool2d(feature_tensor, (pool_size, pool_size)).flatten(1)
    return get_flat_feature(feature_tensor)


class FeatureProjector(nn.Module):
    def __init__(self, student_dim, teacher_dim, projector_dim, pool_size):
        super().__init__()
        self.pool_size = pool_size
        self.student_proj = nn.Linear(student_dim, projector_dim)
        self.teacher_proj = nn.Linear(teacher_dim, projector_dim)

    def forward(self, student_feature, teacher_feature):
        student_embed = self.student_proj(get_pooled_feature(student_feature, self.pool_size))
        teacher_embed = self.teacher_proj(get_pooled_feature(teacher_feature, self.pool_size))
        return student_embed, teacher_embed


def build_feature_projector(student_feature, teacher_feature, config_data):
    pool_size = int(config_data.get("feature_pool_size", 1))
    student_dim = get_feature_dim(student_feature, pool_size)
    teacher_dim = get_feature_dim(teacher_feature, pool_size)
    projector_dim = int(config_data.get("projector_dim", max(student_dim, teacher_dim)))
    return FeatureProjector(student_dim, teacher_dim, projector_dim, pool_size)


def get_feature_loss(student_embed, teacher_embed, loss_name):
    loss_map = {
        "mse": lambda: F.mse_loss(student_embed, teacher_embed),
        "cosine": lambda: 1.0 - F.cosine_similarity(student_embed, teacher_embed, dim=1).mean(),
    }
    return loss_map[loss_name]()


def get_feature_loss_data(student_feature, teacher_feature, projector, config_data):
    loss_name = config_data["feature_loss_type"]
    student_embed, teacher_embed = projector(student_feature, teacher_feature)
    feature_loss = get_feature_loss(student_embed, teacher_embed, loss_name)
    return {
        "feature_loss": feature_loss,
        "student_embed": student_embed,
        "teacher_embed": teacher_embed,
    }
