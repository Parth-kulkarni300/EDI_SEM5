import torch
import torch.nn as nn
from torchvision import models


class NeuroLensConvNeXtTiny(nn.Module):
    """
    ConvNeXt-Tiny classifier for 2.5D MRI brain slices.
    Uses LayerNorm (batch-size independent) and stochastic depth regularization.
    """

    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5, drop_path_rate=0.2):
        super().__init__()

        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = models.convnext_tiny(
            weights=weights,
            stochastic_depth_prob=drop_path_rate,
        )

        # Preserve pretrained classifier[0] (LayerNorm2d) and classifier[1] (Flatten),
        # and replace only the final linear projection layer classifier[2].
        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def extract_features(self, x):
        """Return 768-dim LayerNorm-normalized pooled features before the classification head."""
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = self.backbone.classifier[0](x)  # LayerNorm2d(768)
        x = self.backbone.classifier[1](x)  # Flatten
        return x

    def get_gradcam_target_layer(self):
        """Return the final spatial convolutional stage (Stage 4) for Grad-CAM hooks."""
        return self.backbone.features[-1]

    def forward(self, x):
        return self.backbone(x)


def build_model(
    num_classes=2,
    pretrained=True,
    device="cpu",
    arch="convnext_tiny",
    dropout_rate=0.5,
    drop_path_rate=0.2,
):
    if arch != "convnext_tiny":
        raise ValueError(
            f"Unsupported architecture '{arch}'. Only 'convnext_tiny' is enabled."
        )
    model = NeuroLensConvNeXtTiny(
        num_classes=num_classes,
        pretrained=pretrained,
        dropout_rate=dropout_rate,
        drop_path_rate=drop_path_rate,
    )
    return model.to(device)


if __name__ == "__main__":
    model = build_model(pretrained=False)
    dummy_input = torch.randn(4, 3, 224, 224)
    out = model(dummy_input)
    feats = model.extract_features(dummy_input)
    print("ConvNeXt-Tiny architecture loaded successfully.")
    print(f"Input shape: {dummy_input.shape} -> Output shape: {out.shape} | Features: {feats.shape}")
