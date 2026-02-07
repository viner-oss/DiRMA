import torch
import torch.nn as nn
from torchvision.models import efficientnet_b0, EfficientNet_B0_Weights


def _replace_first_conv(model: nn.Module, in_channels: int, pretrained: bool):
    first_conv = model.features[0][0]
    if first_conv.in_channels == in_channels:
        return

    new_conv = nn.Conv2d(
        in_channels,
        first_conv.out_channels,
        kernel_size=first_conv.kernel_size,
        stride=first_conv.stride,
        padding=first_conv.padding,
        bias=False,
    )

    if pretrained and first_conv.weight is not None:
        with torch.no_grad():
            old_w = first_conv.weight.data
            if in_channels == 1:
                new_w = old_w.mean(dim=1, keepdim=True)
            else:
                new_w = new_conv.weight.data
            if new_conv.weight.shape == new_w.shape:
                new_conv.weight.data.copy_(new_w)

    model.features[0][0] = new_conv


class ShallowEfficientNet(nn.Module):
    def __init__(self, original_model, truncate_at_block=4):
        super().__init__()
        self.features = nn.Sequential(*list(original_model.features.children())[:truncate_at_block + 1])

    def forward(self, x):
        return self.features(x)


class DeepEfficientNet(nn.Module):
    def __init__(self, original_model):
        super().__init__()
        self.features = original_model.features
        self.avgpool = nn.AdaptiveAvgPool2d(1)
        self.flatten = nn.Flatten()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = self.flatten(x)
        return x


def get_shallow_efficientnet(in_channels: int = 3, pretrained: bool = True, truncate_at: int = 4) -> nn.Module:
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    base_model = efficientnet_b0(weights=weights)
    if in_channels != 3: _replace_first_conv(base_model, in_channels, pretrained)
    return ShallowEfficientNet(base_model, truncate_at_block=truncate_at)


def get_deep_efficientnet(in_channels: int = 3, pretrained: bool = True) -> nn.Module:
    weights = EfficientNet_B0_Weights.DEFAULT if pretrained else None
    base_model = efficientnet_b0(weights=weights)
    if in_channels != 3: _replace_first_conv(base_model, in_channels, pretrained)
    return DeepEfficientNet(base_model)