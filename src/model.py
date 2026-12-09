import torch
import torch.nn as nn
from torchvision import models

class NeuroLensResNet18(nn.Module):
    """
    ResNet18 classifier for 2.5D MRI brain slices.
    """
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super(NeuroLensResNet18, self).__init__()
        
        if pretrained:
            weights = models.ResNet18_Weights.DEFAULT
            self.backbone = models.resnet18(weights=weights)
        else:
            self.backbone = models.resnet18(weights=None)

        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


class NeuroLensDenseNet121(nn.Module):
    """
    DenseNet121 classifier for 2.5D MRI brain slices (strong medical imaging baseline).
    """
    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5):
        super(NeuroLensDenseNet121, self).__init__()

        if pretrained:
            weights = models.DenseNet121_Weights.DEFAULT
            self.backbone = models.densenet121(weights=weights)
        else:
            self.backbone = models.densenet121(weights=None)

        in_features = self.backbone.classifier.in_features
        self.backbone.classifier = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes)
        )

    def forward(self, x):
        return self.backbone(x)


def build_model(num_classes=2, pretrained=True, device="cpu", arch="resnet18", dropout_rate=0.5):
    if arch == "densenet121":
        model = NeuroLensDenseNet121(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    elif arch == "resnet18":
        model = NeuroLensResNet18(num_classes=num_classes, pretrained=pretrained, dropout_rate=dropout_rate)
    else:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose 'resnet18' or 'densenet121'.")
    return model.to(device)

if __name__ == "__main__":
    model = build_model()
    dummy_input = torch.randn(4, 3, 224, 224)
    out = model(dummy_input)
    print("Model architecture loaded successfully.")
    print(f"Input shape: {dummy_input.shape} -> Output shape: {out.shape}")
