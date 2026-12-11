import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


class NeuroLensConvNeXtTiny(nn.Module):
    """
    ConvNeXt-Tiny classifier for 2.5D MRI brain slices (single-view / Cell 6 compatible).
    Uses LayerNorm (batch-size independent) and stochastic depth regularization.
    """

    def __init__(self, num_classes=2, pretrained=True, dropout_rate=0.5, drop_path_rate=0.2):
        super().__init__()
        self.arch = "convnext_tiny"
        self.use_view_attention = False

        weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
        self.backbone = models.convnext_tiny(
            weights=weights,
            stochastic_depth_prob=drop_path_rate,
        )

        in_features = self.backbone.classifier[2].in_features
        self.backbone.classifier[2] = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def extract_features(self, x):
        """Return 768-dim LayerNorm-normalized pooled features before the classification head."""
        x = self.backbone.features(x)
        x = self.backbone.avgpool(x)
        x = self.backbone.classifier[0](x)
        x = self.backbone.classifier[1](x)
        return x

    def get_gradcam_target_layer(self):
        """Return the final spatial convolutional stage (Stage 4) for Grad-CAM hooks."""
        return self.backbone.features[-1]

    def forward(self, x):
        return self.backbone(x)


class NeuroLensBackbone(nn.Module):
    """
    Unified 2.5D MRI classifier supporting ConvNeXt-Tiny, Swin-T, ResNet18, and ViT-B/16,
    with learnable Gated View-Attention Pooling to weight important MRI planes/slices higher.
    """

    SUPPORTED_ARCHS = ("convnext_tiny", "swin_t", "resnet18", "vit_b_16")

    def __init__(
        self,
        arch="convnext_tiny",
        num_classes=2,
        pretrained=True,
        dropout_rate=0.5,
        drop_path_rate=0.2,
        use_view_attention=True,
    ):
        super().__init__()
        if arch not in self.SUPPORTED_ARCHS:
            raise ValueError(f"Unsupported architecture '{arch}'. Choose from {self.SUPPORTED_ARCHS}.")

        self.arch = arch
        self.use_view_attention = use_view_attention

        if arch == "convnext_tiny":
            weights = models.ConvNeXt_Tiny_Weights.DEFAULT if pretrained else None
            self.backbone = models.convnext_tiny(weights=weights, stochastic_depth_prob=drop_path_rate)
            self.feat_dim = self.backbone.classifier[2].in_features
            self.backbone.classifier[2] = nn.Identity()
        elif arch == "swin_t":
            weights = models.Swin_T_Weights.DEFAULT if pretrained else None
            self.backbone = models.swin_t(weights=weights)
            self.feat_dim = self.backbone.head.in_features
            self.backbone.head = nn.Identity()
        elif arch == "resnet18":
            weights = models.ResNet18_Weights.DEFAULT if pretrained else None
            self.backbone = models.resnet18(weights=weights)
            self.feat_dim = self.backbone.fc.in_features
            self.backbone.fc = nn.Identity()
        elif arch == "vit_b_16":
            weights = models.ViT_B_16_Weights.DEFAULT if pretrained else None
            self.backbone = models.vit_b_16(weights=weights)
            self.feat_dim = self.backbone.heads.head.in_features
            self.backbone.heads = nn.Identity()

        # Learnable attention gate over the K orthogonal MRI views (only feat_dim + 1 params)
        self.view_attn = nn.Linear(self.feat_dim, 1) if use_view_attention else None
        self.head = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(self.feat_dim, num_classes),
        )

    def extract_features(self, x):
        """Extract [N, feat_dim] pooled representation for a batch of 2.5D slices."""
        return self.backbone(x)

    def get_gradcam_target_layer(self):
        """Return spatial convolutional/feature block for Grad-CAM where applicable."""
        if self.arch == "convnext_tiny":
            return self.backbone.features[-1]
        if self.arch == "resnet18":
            return self.backbone.layer4
        if self.arch == "swin_t":
            return self.backbone.features[-1]
        return None

    def forward_bag(self, x_bag, return_weights=False):
        """
        Process a 5D subject bag [B, K, 3, H, W] using attention-weighted view pooling.
        """
        bsz, k_views, c, h, w = x_bag.shape
        feats = self.extract_features(x_bag.view(bsz * k_views, c, h, w)).view(bsz, k_views, self.feat_dim)

        if self.view_attn is not None:
            attn_logits = self.view_attn(feats)  # [B, K, 1]
            attn_weights = torch.softmax(attn_logits, dim=1)  # [B, K, 1]
            pooled = (attn_weights * feats).sum(dim=1)  # [B, D]
        else:
            attn_weights = torch.full((bsz, k_views, 1), 1.0 / k_views, device=feats.device, dtype=feats.dtype)
            pooled = feats.mean(dim=1)

        logits = self.head(pooled)
        if return_weights:
            return logits, attn_weights.squeeze(-1)
        return logits

    def forward(self, x):
        if x.ndim == 5:
            return self.forward_bag(x)
        feats = self.extract_features(x)
        return self.head(feats)


class NeuroLensEnsemble(nn.Module):
    """
    Single unified multi-architecture ensemble combining ConvNeXt-Tiny, Swin-T,
    ResNet18, and ViT-B/16 with learned importance weights.
    """

    def __init__(self, models_dict, model_weights, threshold=0.50):
        super().__init__()
        self.archs = list(models_dict.keys())
        self.models = nn.ModuleDict(models_dict)

        w = torch.tensor([float(model_weights[a]) for a in self.archs], dtype=torch.float32)
        w = w / w.sum().clamp(min=1e-8)
        self.register_buffer("model_weights", w)
        self.threshold = float(threshold)

    def predict_probs(self, x, use_tta=False):
        """Return weighted ensemble class probabilities [B, 2]."""
        probs_sum = None
        for idx, arch in enumerate(self.archs):
            m = self.models[arch]
            logits = m(x)
            if use_tta:
                logits_flip = m(torch.flip(x, dims=[-1]))
                logits = 0.5 * (logits + logits_flip)
            probs = torch.softmax(logits.float(), dim=-1)
            weighted = self.model_weights[idx] * probs
            probs_sum = weighted if probs_sum is None else (probs_sum + weighted)
        return probs_sum

    def forward(self, x):
        probs = self.predict_probs(x, use_tta=False).clamp(1e-6, 1.0 - 1e-6)
        return torch.log(probs)


def load_ensemble_checkpoint(ckpt_path, device="cpu"):
    """Load a unified NeuroLensEnsemble saved by train_ensemble.py."""
    payload = torch.load(ckpt_path, map_location=device)
    archs = payload["archs"]
    weights = payload["weights"]
    threshold = payload.get("threshold", 0.50)
    use_view_attention = payload.get("use_view_attention", True)
    dropout_rate = payload.get("dropout_rate", 0.5)

    models_dict = {}
    for arch in archs:
        m = NeuroLensBackbone(
            arch=arch,
            num_classes=2,
            pretrained=False,
            dropout_rate=dropout_rate,
            drop_path_rate=0.0,
            use_view_attention=use_view_attention,
        )
        m.load_state_dict(payload["state_dicts"][arch])
        m.eval()
        models_dict[arch] = m

    ensemble = NeuroLensEnsemble(models_dict, weights, threshold=threshold).to(device)
    ensemble.eval()
    return ensemble, payload


class NeuroLensMC3_18(nn.Module):
    """
    3D Volumetric Mixed-Convolution ResNet (MC3-18) classifier for [B, 3, D, H, W] MRI volumes.
    Matches `best_mc3_18_3d_v5.pth` (`backbone.stem`, `backbone.layer1..4`, `backbone.fc`).
    """

    def __init__(self, num_classes=2, pretrained=False, dropout_rate=0.5):
        super().__init__()
        self.arch = "mc3_18"
        self.is_3d = True
        self.use_view_attention = False

        weights = models.video.MC3_18_Weights.DEFAULT if pretrained else None
        self.backbone = models.video.mc3_18(weights=weights)
        in_features = self.backbone.fc.in_features
        self.backbone.fc = nn.Sequential(
            nn.Dropout(p=dropout_rate),
            nn.Linear(in_features, num_classes),
        )

    def get_gradcam_target_layer(self):
        """Return final 3D residual stage (layer4) for 3D Grad-CAM / Grad-CAM++ hooks."""
        return self.backbone.layer4

    def forward(self, x):
        return self.backbone(x)


def build_model(
    num_classes=2,
    pretrained=True,
    device="cpu",
    arch="convnext_tiny",
    dropout_rate=0.5,
    drop_path_rate=0.2,
    use_view_attention=False,
):
    if arch == "mc3_18":
        model = NeuroLensMC3_18(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout_rate,
        )
    elif arch == "convnext_tiny" and not use_view_attention:
        model = NeuroLensConvNeXtTiny(
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
        )
    else:
        model = NeuroLensBackbone(
            arch=arch,
            num_classes=num_classes,
            pretrained=pretrained,
            dropout_rate=dropout_rate,
            drop_path_rate=drop_path_rate,
            use_view_attention=use_view_attention,
        )
    return model.to(device)


if __name__ == "__main__":
    x4 = torch.randn(2, 3, 224, 224)
    x5 = torch.randn(2, 9, 3, 224, 224)
    for arch in NeuroLensBackbone.SUPPORTED_ARCHS:
        m = build_model(pretrained=False, arch=arch, use_view_attention=True)
        out4 = m(x4)
        out5, w5 = m.forward_bag(x5, return_weights=True)
        print(f"{arch:14s} -> 4D={tuple(out4.shape)} | 5D={tuple(out5.shape)} | attn_sum={float(w5[0].sum()):.2f}")
