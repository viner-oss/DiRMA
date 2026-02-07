import torch
import torch.nn as nn
import torchvision.models as models

def resnet(depth: int, num_classes: int = 3, pretrained: bool = True, freeze_backbone: bool = False,
               dropout: float = 0.5):
    model_map = {
        18: models.resnet18,
        34: models.resnet34,
        50: models.resnet50,
        101: models.resnet101
    }

    if depth not in model_map:
        raise ValueError(f"Unsupported ResNet depth: {depth}. Choose from {list(model_map.keys())}")

    weights = "DEFAULT" if pretrained else None
    model = model_map[depth](weights=weights)

    if freeze_backbone:
        for param in model.parameters():
            param.requires_grad = False

    in_features = model.fc.in_features

    model.fc = nn.Sequential(
        nn.Dropout(p=dropout),
        nn.Linear(in_features, num_classes)
    )

    return model

if __name__ == '__main__':
    # demo 1:
    model_r18 = resnet(depth=18, num_classes=3, pretrained=True)
    print(f"[ResNet18] FC Layer: {model_r18.fc}")

    # demo 2: freeze_backbone
    model_r50 = resnet(depth=50, num_classes=3, pretrained=True, freeze_backbone=True)

    # freeze check
    print(f"\n[ResNet50] Backbone (conv1) requires grad: {model_r50.conv1.weight.requires_grad}")
    print(f"[ResNet50] Head (fc) requires grad: {model_r50.fc[1].weight.requires_grad}")

    # input check
    dummy_input = torch.randn(2, 3, 224, 224)  # Batch=2, RGB, 224x224
    output = model_r50(dummy_input)
    print(f"\nOutput Shape: {output.shape}")