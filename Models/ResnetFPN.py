import torch
import torch.nn as nn
import torchvision
from torchvision.models.feature_extraction import create_feature_extractor
from torchvision.ops import FeaturePyramidNetwork

class ResNetFPN(nn.Module):
    def __init__(self, backbone, return_nodes, in_channels_list, fpn_channels, num_classes, dropout):
        super(ResNetFPN, self).__init__()
        self.feature_extractor = create_feature_extractor(backbone, return_nodes=return_nodes)

        self.fpn = FeaturePyramidNetwork(in_channels_list=in_channels_list, out_channels=fpn_channels)

        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.dropout = nn.Dropout(p=dropout)

        self.fc = nn.Linear(fpn_channels * 4, num_classes)

    def forward(self, x):
        features = self.feature_extractor(x)

        fpn_features = self.fpn(features)

        concat_features = torch.cat([
            self.avg_pool(feat).flatten(1)
            for feat in fpn_features.values()
        ], dim=1)

        out = self.dropout(concat_features)
        out = self.fc(out)
        return out

def resnet_fpn(depth: int, num_classes: int = 3, fpn_channels: int = 64, pretrained: bool = True,
                   freeze_backbone: bool = False, dropout: float = 0.5):
    if depth in [18, 34]:
        backbone_cls = torchvision.models.resnet18 if depth == 18 else torchvision.models.resnet34
        in_channels_list = [64, 128, 256, 512]
    elif depth in [50, 101]:
        backbone_cls = torchvision.models.resnet50 if depth == 50 else torchvision.models.resnet101
        in_channels_list = [256, 512, 1024, 2048]
    else:
        raise ValueError(f"Unsupported depth: {depth}")

    weights = "DEFAULT" if pretrained else None
    backbone = backbone_cls(weights=weights)

    if freeze_backbone:
        for param in backbone.parameters():
            param.requires_grad = False

    return_nodes = {
        'layer1': 'feat1',
        'layer2': 'feat2',
        'layer3': 'feat3',
        'layer4': 'feat4'
    }

    model = ResNetFPN(
        backbone=backbone,
        return_nodes=return_nodes,
        in_channels_list=in_channels_list,
        fpn_channels=fpn_channels,
        num_classes=num_classes,
        dropout=dropout
    )

    return model

if __name__ == '__main__':
    # demo 1: ResNet18 + FPN64
    model = resnet_fpn(
        depth=18,
        num_classes=3,
        fpn_channels=64,
        pretrained=True,
        freeze_backbone=True
    )

    print(f"Model Created: ResNet18 + FPN (Dim=64)")

    # input check (Batch=2)
    dummy_input = torch.randn(2, 3, 224, 224)
    output = model(dummy_input)
    print(f"Output Shape: {output.shape}")

    # freeze check
    print(f"Backbone Frozen? {not model.feature_extractor.layer1[0].conv1.weight.requires_grad}")
    print(f"FPN Frozen? {not model.fpn.layer_blocks[0].weight.requires_grad}")