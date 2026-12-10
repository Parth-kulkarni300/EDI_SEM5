import torch
import torch.nn as nn
from torchvision import models


class NeuroLensResNet18(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super().__init__()
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        self.backbone = models.resnet18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class NeuroLensDenseNet121(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super().__init__()
        weights = models.DenseNet121_Weights.DEFAULT if pretrained else None
        self.backbone = models.densenet121(weights=weights)
        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class NeuroLensConvNeXtTiny(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super().__init__()
        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = models.convnext_tiny(weights=weights)
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class NeuroLensEfficientNetB0(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super().__init__()
        weights = models.EfficientNet_B0_Weights.DEFAULT if pretrained else None
        self.backbone = models.efficientnet_b0(weights=weights)
        in_features = self.backbone.classifier[1].in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class NeuroLensViTB16(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super().__init__()
        weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
        self.backbone = models.vit_b_16(weights=weights)
        in_features = self.backbone.heads.head.in_features
        self.backbone.heads.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class NeuroLensSwinT(nn.Module):
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super().__init__()
        weights = models.Swin_T_Weights.DEFAULT if pretrained else None
        self.backbone = models.swin_t(weights=weights)
        in_features = self.backbone.head.in_features
        self.backbone.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


def build_model(num_classes=2, pretrained=True, device="cpu", arch="resnet18", dropout_rate=0.5):
    registry = {
        "resnet18": NeuroLensResNet18,
        "densenet121": NeuroLensDenseNet121,
        "convnext_tiny": NeuroLensConvNeXtTiny,
        "efficientnet_b0": NeuroLensEfficientNetB0,
        "vit_b_16": NeuroLensViTB16,
        "swin_t": NeuroLensSwinT,
    }
    if arch not in registry:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {list(registry.keys())}.")
    return registry[arch](num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate).to(device)
