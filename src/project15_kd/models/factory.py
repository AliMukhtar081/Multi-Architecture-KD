import torch
from torch import nn
import torch.nn.functional as F


def get_conv3x3(in_channels, out_channels, stride):
    return nn.Conv2d(
        in_channels,
        out_channels,
        kernel_size=3,
        stride=stride,
        padding=1,
        bias=False,
    )


def get_flat_feature(feature_tensor):
    if feature_tensor.dim() == 4:
        return torch.flatten(F.adaptive_avg_pool2d(feature_tensor, (1, 1)), 1)
    return feature_tensor


class ResBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.conv1 = get_conv3x3(in_channels, out_channels, stride)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = get_conv3x3(out_channels, out_channels, 1)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )

    def forward(self, image):
        out = self.conv1(image)
        out = self.bn1(out)
        out = self.relu(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = out + self.shortcut(image)
        out = self.relu(out)
        return out


class CifarResNet(nn.Module):
    def __init__(self, depth, num_classes):
        super().__init__()
        block_count = (depth - 2) // 6
        self.in_channels = 16
        self.stem = nn.Sequential(
            get_conv3x3(3, 16, 1),
            nn.BatchNorm2d(16),
            nn.ReLU(inplace=True),
        )
        self.layer1 = self.get_layer(16, block_count, 1)
        self.layer2 = self.get_layer(32, block_count, 2)
        self.layer3 = self.get_layer(64, block_count, 2)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def get_layer(self, out_channels, block_count, stride):
        step_list = []
        stride_list = [stride] + [1] * (block_count - 1)
        for stride_value in stride_list:
            step_list.append(ResBlock(self.in_channels, out_channels, stride_value))
            self.in_channels = out_channels
        return nn.Sequential(*step_list)

    def forward_with_features(self, image):
        stem = self.stem(image)
        layer1 = self.layer1(stem)
        mid = self.layer2(layer1)
        late = self.layer3(mid)
        embed = torch.flatten(self.pool(late), 1)
        logits = self.fc(embed)
        return {
            "logits": logits,
            "features": {
                "stem": stem,
                "mid": mid,
                "late": late,
                "embed": embed,
            },
        }

    def forward(self, image):
        return self.forward_with_features(image)["logits"]


class WideBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, drop_rate):
        super().__init__()
        self.bn1 = nn.BatchNorm2d(in_channels)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = get_conv3x3(in_channels, out_channels, stride)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = get_conv3x3(out_channels, out_channels, 1)
        self.drop = nn.Dropout(p=drop_rate) if drop_rate > 0 else nn.Identity()
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False)
            )

    def forward(self, image):
        out = self.bn1(image)
        out = self.relu1(out)
        out = self.conv1(out)
        out = self.bn2(out)
        out = self.relu2(out)
        out = self.drop(out)
        out = self.conv2(out)
        out = out + self.shortcut(image)
        return out


class WideLayer(nn.Module):
    def __init__(self, in_channels, out_channels, block_count, stride, drop_rate):
        super().__init__()
        step_list = []
        stride_list = [stride] + [1] * (block_count - 1)
        now_channels = in_channels
        for stride_value in stride_list:
            step_list.append(WideBlock(now_channels, out_channels, stride_value, drop_rate))
            now_channels = out_channels
        self.layer = nn.Sequential(*step_list)

    def forward(self, image):
        return self.layer(image)


class CifarWideResNet(nn.Module):
    def __init__(self, depth, width, num_classes, drop_rate=0.0):
        super().__init__()
        block_count = (depth - 4) // 6
        channel_list = [16, 16 * width, 32 * width, 64 * width]
        self.stem = get_conv3x3(3, channel_list[0], 1)
        self.layer1 = WideLayer(channel_list[0], channel_list[1], block_count, 1, drop_rate)
        self.layer2 = WideLayer(channel_list[1], channel_list[2], block_count, 2, drop_rate)
        self.layer3 = WideLayer(channel_list[2], channel_list[3], block_count, 2, drop_rate)
        self.bn = nn.BatchNorm2d(channel_list[3])
        self.relu = nn.ReLU(inplace=True)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(channel_list[3], num_classes)

    def forward_with_features(self, image):
        stem = self.stem(image)
        layer1 = self.layer1(stem)
        mid = self.layer2(layer1)
        late = self.layer3(mid)
        late = self.bn(late)
        late = self.relu(late)
        embed = torch.flatten(self.pool(late), 1)
        logits = self.fc(embed)
        return {
            "logits": logits,
            "features": {
                "stem": stem,
                "mid": mid,
                "late": late,
                "embed": embed,
            },
        }

    def forward(self, image):
        return self.forward_with_features(image)["logits"]


class MobileBlock(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        mid_channels = int(in_channels * expand_ratio)
        self.use_shortcut = stride == 1 and in_channels == out_channels
        step_list = []
        if expand_ratio != 1:
            step_list.extend(
                [
                    nn.Conv2d(in_channels, mid_channels, kernel_size=1, bias=False),
                    nn.BatchNorm2d(mid_channels),
                    nn.ReLU6(inplace=True),
                ]
            )
        step_list.extend(
            [
                nn.Conv2d(
                    mid_channels,
                    mid_channels,
                    kernel_size=3,
                    stride=stride,
                    padding=1,
                    groups=mid_channels,
                    bias=False,
                ),
                nn.BatchNorm2d(mid_channels),
                nn.ReLU6(inplace=True),
                nn.Conv2d(mid_channels, out_channels, kernel_size=1, bias=False),
                nn.BatchNorm2d(out_channels),
            ]
        )
        self.block = nn.Sequential(*step_list)

    def forward(self, image):
        out = self.block(image)
        if self.use_shortcut:
            out = image + out
        return out


class CifarMobileNetV2(nn.Module):
    def __init__(self, width, num_classes):
        super().__init__()
        first_channels = int(32 * width)
        last_channels = int(1280 * width) if width > 1.0 else 1280
        self.stem = nn.Sequential(
            nn.Conv2d(3, first_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(first_channels),
            nn.ReLU6(inplace=True),
        )
        block_data = [
            [1, 16, 1, 1],
            [6, 24, 2, 1],
            [6, 32, 3, 2],
            [6, 64, 4, 2],
            [6, 96, 3, 1],
            [6, 160, 3, 2],
            [6, 320, 1, 1],
        ]
        stage_list = []
        in_channels = first_channels
        for expand_ratio, out_channels, block_count, stride in block_data:
            now_channels = int(out_channels * width)
            stride_list = [stride] + [1] * (block_count - 1)
            block_list = []
            for stride_value in stride_list:
                block_list.append(MobileBlock(in_channels, now_channels, stride_value, expand_ratio))
                in_channels = now_channels
            stage_list.append(nn.Sequential(*block_list))
        self.stage1 = nn.Sequential(*stage_list[:2])
        self.stage2 = nn.Sequential(*stage_list[2:5])
        self.stage3 = nn.Sequential(*stage_list[5:])
        self.head = nn.Sequential(
            nn.Conv2d(in_channels, last_channels, kernel_size=1, bias=False),
            nn.BatchNorm2d(last_channels),
            nn.ReLU6(inplace=True),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(last_channels, num_classes)

    def forward_with_features(self, image):
        stem = self.stem(image)
        stage1 = self.stage1(stem)
        mid = self.stage2(stage1)
        late = self.stage3(mid)
        late = self.head(late)
        embed = torch.flatten(self.pool(late), 1)
        logits = self.fc(embed)
        return {
            "logits": logits,
            "features": {
                "stem": stem,
                "mid": mid,
                "late": late,
                "embed": embed,
            },
        }

    def forward(self, image):
        return self.forward_with_features(image)["logits"]


class ConvBNAct(nn.Sequential):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=None, groups=1):
        if padding is None:
            padding = kernel_size // 2
        super().__init__(
            nn.Conv2d(
                in_channels,
                out_channels,
                kernel_size=kernel_size,
                stride=stride,
                padding=padding,
                groups=groups,
                bias=False,
            ),
            nn.BatchNorm2d(out_channels),
            nn.SiLU(inplace=True),
        )


class TransformerBlock(nn.Module):
    def __init__(self, embed_dim, num_heads, mlp_ratio=2.0, dropout=0.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_dim)
        self.attn = nn.MultiheadAttention(embed_dim, num_heads, dropout=dropout, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_dim)
        hidden_dim = int(embed_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, hidden_dim),
            nn.SiLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, embed_dim),
        )

    def forward(self, token_data):
        attn_input = self.norm1(token_data)
        attn_out, _ = self.attn(attn_input, attn_input, attn_input, need_weights=False)
        token_data = token_data + attn_out
        token_data = token_data + self.mlp(self.norm2(token_data))
        return token_data


class MobileViTBlock(nn.Module):
    def __init__(self, in_channels, transformer_dim, depth, num_heads, ffn_ratio):
        super().__init__()
        self.local_rep = nn.Sequential(
            ConvBNAct(in_channels, in_channels, kernel_size=3),
            ConvBNAct(in_channels, transformer_dim, kernel_size=1, padding=0),
        )
        self.transformer = nn.Sequential(
            *[TransformerBlock(transformer_dim, num_heads, mlp_ratio=ffn_ratio) for _ in range(depth)]
        )
        self.fusion = nn.Sequential(
            ConvBNAct(transformer_dim, in_channels, kernel_size=1, padding=0),
            ConvBNAct(in_channels * 2, in_channels, kernel_size=3),
        )

    def forward(self, image):
        local_data = self.local_rep(image)
        batch_size, channel_count, height, width = local_data.shape
        token_data = local_data.flatten(2).transpose(1, 2)
        token_data = self.transformer(token_data)
        global_data = token_data.transpose(1, 2).reshape(batch_size, channel_count, height, width)
        fused_data = torch.cat([image, self.fusion[0](global_data)], dim=1)
        return self.fusion[1](fused_data)


class CifarMobileViT(nn.Module):
    def __init__(
        self,
        num_classes,
        stem_channels=16,
        mid_channels=48,
        late_channels=64,
        head_channels=128,
        transformer_dims=None,
        transformer_depths=None,
        transformer_heads=None,
        ffn_ratio=2.0,
    ):
        super().__init__()
        transformer_dims = transformer_dims or [64, 96]
        transformer_depths = transformer_depths or [2, 2]
        transformer_heads = transformer_heads or [4, 4]
        self.stem = ConvBNAct(3, stem_channels, kernel_size=3, stride=1)
        self.stage1 = nn.Sequential(
            MobileBlock(stem_channels, stem_channels * 2, 1, 2),
            MobileBlock(stem_channels * 2, stem_channels * 2, 1, 2),
        )
        self.stage2 = nn.Sequential(
            MobileBlock(stem_channels * 2, mid_channels, 2, 2),
            MobileViTBlock(
                mid_channels,
                transformer_dims[0],
                transformer_depths[0],
                transformer_heads[0],
                ffn_ratio,
            ),
        )
        self.stage3 = nn.Sequential(
            MobileBlock(mid_channels, late_channels, 2, 2),
            MobileViTBlock(
                late_channels,
                transformer_dims[1],
                transformer_depths[1],
                transformer_heads[1],
                ffn_ratio,
            ),
        )
        self.head = ConvBNAct(late_channels, head_channels, kernel_size=1, padding=0)
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(head_channels, num_classes)

    def forward_with_features(self, image):
        stem = self.stem(image)
        stage1 = self.stage1(stem)
        mid = self.stage2(stage1)
        late = self.stage3(mid)
        late = self.head(late)
        embed = torch.flatten(self.pool(late), 1)
        logits = self.fc(embed)
        return {
            "logits": logits,
            "features": {
                "stem": stem,
                "mid": mid,
                "late": late,
                "embed": embed,
            },
        }

    def forward(self, image):
        return self.forward_with_features(image)["logits"]


def get_model_output_data(model, image):
    if hasattr(model, "forward_with_features"):
        return model.forward_with_features(image)
    return {"logits": model(image), "features": {}}


def get_feature_tensor(output_data, feature_name):
    return output_data["features"][feature_name]


def get_teacher_model(config_data):
    teacher_data = config_data["teacher"]
    model_map = {
        "resnet": lambda: CifarResNet(teacher_data["depth"], teacher_data["num_classes"]),
        "wideresnet": lambda: CifarWideResNet(
            teacher_data["depth"],
            teacher_data["width"],
            teacher_data["num_classes"],
        ),
    }
    return model_map[teacher_data["kind"]]()


def get_student_model(config_data):
    student_data = config_data["student"]
    model_map = {
        "resnet": lambda: CifarResNet(student_data["depth"], student_data["num_classes"]),
        "mobilenetv2": lambda: CifarMobileNetV2(student_data["width"], student_data["num_classes"]),
        "mobilevit": lambda: CifarMobileViT(
            num_classes=student_data["num_classes"],
            stem_channels=student_data["stem_channels"],
            mid_channels=student_data["mid_channels"],
            late_channels=student_data["late_channels"],
            head_channels=student_data["head_channels"],
            transformer_dims=list(student_data["transformer_dims"]),
            transformer_depths=list(student_data["transformer_depths"]),
            transformer_heads=list(student_data["transformer_heads"]),
            ffn_ratio=float(student_data["ffn_ratio"]),
        ),
    }
    return model_map[student_data["kind"]]()


def get_model(config_data):
    train_mode = config_data["experiment"]["train_mode"]
    model_map = {
        "teacher_ce": get_teacher_model,
        "student_ce": get_student_model,
        "student_kd": get_student_model,
        "student_feature_kd": get_student_model,
        "student_rsd_kd": get_student_model,
        "student_compress": get_student_model,
    }
    return model_map[train_mode](config_data)
