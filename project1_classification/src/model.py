"""Model construction: pretrained backbone + new classification head."""

import torch.nn as nn
from torchvision import models


def build_model(name, num_classes, pretrained=True, dropout=0.2):
    """Returns (model, backbone_param_names). Head is always newly initialised."""
    name = name.lower()

    if name == "mobilenet_v3_large":
        weights = models.MobileNet_V3_Large_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.mobilenet_v3_large(weights=weights)
        in_f = model.classifier[3].in_features
        model.classifier[3] = nn.Linear(in_f, num_classes)
        head_prefix = "classifier"

    elif name == "efficientnet_b0":
        weights = models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.efficientnet_b0(weights=weights)
        in_f = model.classifier[1].in_features
        model.classifier = nn.Sequential(nn.Dropout(dropout), nn.Linear(in_f, num_classes))
        head_prefix = "classifier"

    elif name == "resnet18":
        weights = models.ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        model = models.resnet18(weights=weights)
        model.fc = nn.Linear(model.fc.in_features, num_classes)
        head_prefix = "fc"

    else:
        raise ValueError(f"Unsupported model '{name}'")

    return model, head_prefix


def set_backbone_frozen(model, head_prefix, frozen):
    """Freeze/unfreeze every parameter that is not part of the head."""
    for pname, param in model.named_parameters():
        if not pname.startswith(head_prefix):
            param.requires_grad = not frozen


def count_parameters(model):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return total, trainable
