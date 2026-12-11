import os
import sys
import math
import time
import tempfile
import argparse
from contextlib import nullcontext
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import SimpleITK as sitk
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, balanced_accuracy_score, roc_auc_score
)

from src.dataset import (
    MRISliceDataset, create_patient_level_splits,
    find_manifest_csv, find_nifti_processed_dir, preload_slice_cache
)
from src.model import NeuroLensBackbone, build_model

# ─────────────────────────────────────────────────────────────────────────────
# Output paths
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR    = Path(__file__).resolve().parent.parent
PLOTS_DIR   = BASE_DIR / "data" / "plots"
BEST_MODEL  = BASE_DIR / "data" / "best_convnext_tiny.pth"
METRICS_CSV = BASE_DIR / "data" / "midsem_test_metrics.csv"
SPLITS_JSON = BASE_DIR / "data" / "dataset_splits.json"

ALT_ROOT    = Path("d:/EDI_PPMI_dataset")
HAS_ALT_DIR = ALT_ROOT.exists()
ALT_PLOTS   = ALT_ROOT / "data" / "plots"
ALT_METRICS = ALT_ROOT / "data" / "midsem_test_metrics.csv"
ALT_MODEL   = ALT_ROOT / "data" / "best_convnext_tiny.pth"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
if HAS_ALT_DIR:
    ALT_PLOTS.mkdir(parents=True, exist_ok=True)


def resolve_training_device():
    """
    Detect accelerator in priority order: CUDA GPU -> TorchTPU -> PyTorch/XLA TPU -> CPU.
    """
    if torch.cuda.is_available():
        return torch.device("cuda")

    # 1. Native TorchTPU (PrivateUse1 'tpu' device)
    try:
        import torch_tpu  # noqa: F401
        if hasattr(torch, "tpu") and torch.tpu.is_available():
            dev = torch.device("tpu")
            _ = (torch.ones(1, device=dev) + 1).cpu()
            return dev
    except Exception:
        pass

    # 2. PyTorch/XLA TPU (Colab v5e-1 PJRT runtime)
    try:
        has_tpu_hint = (
            any(os.path.exists(p) for p in ("/dev/vfio", "/dev/accel0"))
            or any(k in os.environ for k in ("PJRT_DEVICE", "TPU_NAME", "TPU_ACCELERATOR_TYPE", "COLAB_TPU_ADDR"))
        )
        if has_tpu_hint and "PJRT_DEVICE" not in os.environ:
            os.environ["PJRT_DEVICE"] = "TPU"
        import torch_xla
        import torch_xla.core.xla_model as xm
        if "PJRT_DEVICE" not in os.environ:
            os.environ["PJRT_DEVICE"] = "TPU"
        xla_dev = torch_xla.device() if hasattr(torch_xla, "device") else xm.xla_device()
        _ = (torch.ones(1, device=xla_dev) + 1).cpu()
        return xla_dev
    except Exception:
        pass

    return torch.device("cpu")


def is_xla_device(device):
    return "xla" in str(device).lower()


def sync_accelerator(device):
    """Execute pending lazy XLA graphs when running on PyTorch/XLA."""
    if not is_xla_device(device):
        return
    try:
        import torch_xla
        if hasattr(torch_xla, "sync"):
            torch_xla.sync()
            return
    except Exception:
        pass
    import torch_xla.core.xla_model as xm
    xm.mark_step()


def step_optimizer(optimizer, device):
    """Run optimizer.step() with XLA barrier when on PyTorch/XLA."""
    if is_xla_device(device):
        import torch_xla.core.xla_model as xm
        xm.optimizer_step(optimizer, barrier=True)
    else:
        optimizer.step()


def get_amp_tools(device):
    """Return (autocast_ctx_factory, GradScaler) across CUDA, TPU/XLA (bfloat16), and CPU."""
    if device.type == "cuda":
        if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
            return (lambda: torch.amp.autocast("cuda")), torch.amp.GradScaler("cuda")
        return torch.cuda.amp.autocast, torch.cuda.amp.GradScaler()

    if is_xla_device(device):
        try:
            with torch.amp.autocast("xla", dtype=torch.bfloat16):
                pass
            return (lambda: torch.amp.autocast("xla", dtype=torch.bfloat16)), None
        except Exception:
            return nullcontext, None

    if device.type == "tpu":
        try:
            with torch.amp.autocast("tpu", dtype=torch.bfloat16):
                pass
            return (lambda: torch.amp.autocast("tpu", dtype=torch.bfloat16)), None
        except Exception:
            return nullcontext, None

    return nullcontext, None


def freeze_batchnorm(model):
    """Keep BatchNorm stats frozen (protects ResNet18 on small batches; no-op on LayerNorm models)."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


class FocalCrossEntropyLoss(nn.Module):
    """Cross-entropy with optional focal modulation and label smoothing."""

    def __init__(self, weight=None, label_smoothing=0.05, gamma=1.5):
        super().__init__()
        self.register_buffer("weight", weight)
        self.label_smoothing = label_smoothing
        self.gamma = gamma

    def forward(self, logits, targets):
        ce_loss = F.cross_entropy(
            logits,
            targets,
            weight=self.weight,
            reduction="none",
            label_smoothing=self.label_smoothing,
        )
        if self.gamma > 0.0:
            probs = torch.softmax(logits, dim=1)
            pt = probs.gather(1, targets.unsqueeze(1)).squeeze(1).clamp(1e-6, 1.0)
            focal_factor = (1.0 - pt) ** self.gamma
            ce_loss = focal_factor * ce_loss
        return ce_loss.mean()


def build_criterion(device, pd_loss_weight=1.15, label_smoothing=0.05, focal_gamma=0.0):
    loss_weights = torch.tensor([1.0, pd_loss_weight], dtype=torch.float32, device=device)
    if focal_gamma > 0.0:
        return FocalCrossEntropyLoss(
            weight=loss_weights,
            label_smoothing=label_smoothing,
            gamma=focal_gamma,
        )
    return nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=label_smoothing)


def calculate_specificity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, _, _ = cm.ravel()
    return tn / (tn + fp + 1e-8)


def save_plot(fig, name, plots_dir=PLOTS_DIR):
    """Save plot to output directory (and alt directory if present) at 300 DPI."""
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(plots_dir) / name, dpi=300, bbox_inches="tight")
    if HAS_ALT_DIR and Path(plots_dir).resolve() != ALT_PLOTS.resolve():
        fig.savefig(ALT_PLOTS / name, dpi=300, bbox_inches="tight")


def plot_training_curves(history, plots_dir=PLOTS_DIR, title_prefix="ConvNeXt-Tiny"):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#07090e")
    for ax in axes:
        ax.set_facecolor("#07090e")

    axes[0].plot(epochs, history["train_loss"], color="#3b82f6", lw=2.5, marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], color="#8b5cf6", lw=2.5, marker="s", ls="--", label="Val Loss")
    axes[0].set_title(f"① Training vs Validation Loss ({title_prefix})", color="#f8fafc", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#94a3b8")
    axes[0].set_ylabel("Loss", color="#94a3b8")
    axes[0].tick_params(colors="#94a3b8")
    axes[0].grid(True, color="#1e293b", ls=":")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    axes[1].plot(epochs, history["train_bal_acc"], color="#10b981", lw=2.5, marker="o", label="Train Balanced Acc (%)")
    axes[1].plot(epochs, history["val_bal_acc"], color="#06b6d4", lw=2.5, marker="s", ls="--", label="Val Balanced Acc (%)")
    if history.get("unfreeze_epoch"):
        axes[1].axvline(history["unfreeze_epoch"], color="#f59e0b", ls=":", lw=2, label=f"Fine-tune start (ep {history['unfreeze_epoch']})")
    axes[1].set_title("② Training vs Validation Balanced Accuracy", color="#f8fafc", fontsize=12, fontweight="bold")
    axes[1].set_xlabel("Epoch", color="#94a3b8")
    axes[1].set_ylabel("Balanced Accuracy (%)", color="#94a3b8")
    axes[1].tick_params(colors="#94a3b8")
    axes[1].grid(True, color="#1e293b", ls=":")
    axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    plt.tight_layout()
    save_plot(fig, "plot1_training_validation_loss.png", plots_dir=plots_dir)
    save_plot(fig, "training_curves.png", plots_dir=plots_dir)
    plt.close(fig)
    print("Saved training curves.")


def plot_confusion_matrix_heatmap(cm, plots_dir=PLOTS_DIR, title="④ ConvNeXt-Tiny Confusion Matrix"):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#07090e")
    ax.set_facecolor("#07090e")

    cax = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(cax)

    labels = ["Healthy Control", "Parkinson's"]
    ax.set_xticks([0, 1])
    ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="#f8fafc", fontsize=10, fontweight="bold")
    ax.set_yticklabels(labels, color="#f8fafc", fontsize=10, fontweight="bold")

    for i in range(2):
        for j in range(2):
            ax.text(
                j, i, str(cm[i, j]), ha="center", va="center",
                color="white" if cm[i, j] > cm.max() / 2 else "#cbd5e1",
                fontsize=16, fontweight="bold"
            )

    ax.set_title(title, color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label", color="#94a3b8")
    ax.set_ylabel("True Clinical Label", color="#94a3b8")

    plt.tight_layout()
    save_plot(fig, "plot4_confusion_matrix.png", plots_dir=plots_dir)
    save_plot(fig, "confusion_matrix.png", plots_dir=plots_dir)
    plt.close(fig)
    print("Saved confusion matrix plot.")


def get_arch_layer_tiers(arch, unfreeze_blocks="stage4"):
    """
    Return (head_prefixes, top_prefixes, mid_prefixes) across all supported backbones
    for Layer-wise Learning Rate Decay (parameter importance weighting).
    """
    if arch == "convnext_tiny":
        head = ("head.", "view_attn.", "backbone.classifier")
        if unfreeze_blocks == "last1":
            return head, ("backbone.features.7.2",), ()
        if unfreeze_blocks == "last2":
            return head, ("backbone.features.7.1", "backbone.features.7.2"), ()
        if unfreeze_blocks == "llrd":
            return head, ("backbone.features.6", "backbone.features.7"), ("backbone.features.5",)
        if unfreeze_blocks == "stage3_4":
            return head, ("backbone.features.6", "backbone.features.7"), ("backbone.features.4", "backbone.features.5")
        return head, ("backbone.features.6", "backbone.features.7"), ()

    if arch == "swin_t":
        head = ("head.", "view_attn.", "backbone.head", "backbone.norm")
        if unfreeze_blocks in ("last1", "last2"):
            return head, ("backbone.features.7",), ()
        if unfreeze_blocks in ("llrd", "stage3_4"):
            return head, ("backbone.features.6", "backbone.features.7"), ("backbone.features.5",)
        return head, ("backbone.features.6", "backbone.features.7"), ()

    if arch == "resnet18":
        head = ("head.", "view_attn.", "backbone.fc")
        if unfreeze_blocks in ("last1", "last2"):
            return head, ("backbone.layer4.1",), ()
        if unfreeze_blocks in ("llrd", "stage3_4"):
            return head, ("backbone.layer4",), ("backbone.layer3",)
        return head, ("backbone.layer4",), ()

    if arch == "vit_b_16":
        head = ("head.", "view_attn.", "backbone.heads", "backbone.encoder.ln")
        if unfreeze_blocks in ("last1", "last2"):
            return head, ("backbone.encoder.layers.encoder_layer_11",), ()
        if unfreeze_blocks in ("llrd", "stage3_4"):
            return (
                head,
                ("backbone.encoder.layers.encoder_layer_10", "backbone.encoder.layers.encoder_layer_11"),
                ("backbone.encoder.layers.encoder_layer_8", "backbone.encoder.layers.encoder_layer_9"),
            )
        return head, ("backbone.encoder.layers.encoder_layer_10", "backbone.encoder.layers.encoder_layer_11"), ()

    raise ValueError(f"Unsupported architecture '{arch}'")


def configure_trainable_layers(model, phase, unfreeze_blocks="stage4"):
    """
    Phase 1: train task head + view attention gate only.
    Phase 2: unfreeze top + optional mid blocks (BatchNorm stays frozen).
    """
    arch = getattr(model, "arch", "convnext_tiny")
    head_pfx, top_pfx, mid_pfx = get_arch_layer_tiers(arch, unfreeze_blocks=unfreeze_blocks)

    if phase == 1:
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(head_pfx)
    else:
        active_pfx = head_pfx + top_pfx + mid_pfx
        for name, param in model.named_parameters():
            param.requires_grad = name.startswith(active_pfx)

    freeze_batchnorm(model)


def make_optimizer(model, backbone_lr, head_lr, weight_decay=5e-2, unfreeze_blocks="stage4", llrd_mid_mult=0.25):
    """
    Layer-wise Learning Rate Decay (LLRD) AdamW:
      - Head + ViewAttention: 1.0 * head_lr
      - Top semantic stage:   1.0 * backbone_lr
      - Mid semantic stage:   llrd_mid_mult * backbone_lr (lower importance)
    Biases, LayerNorm, and layer_scale parameters are excluded from weight decay.
    """
    arch = getattr(model, "arch", "convnext_tiny")
    head_pfx, top_pfx, mid_pfx = get_arch_layer_tiers(arch, unfreeze_blocks=unfreeze_blocks)

    buckets = {
        ("head", True): [], ("head", False): [],
        ("top", True): [], ("top", False): [],
        ("mid", True): [], ("mid", False): [],
    }

    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim < 2 or name.endswith(".bias") or "layer_scale" in name or "pos_embedding" in name or "class_token" in name
        if name.startswith(head_pfx):
            tier = "head"
        elif name.startswith(mid_pfx):
            tier = "mid"
        else:
            tier = "top"
        buckets[(tier, not is_no_decay)].append(param)

    tier_lrs = {
        "head": head_lr,
        "top": backbone_lr,
        "mid": backbone_lr * llrd_mid_mult,
    }
    param_groups = []
    for (tier, do_decay), params in buckets.items():
        if not params:
            continue
        param_groups.append({
            "params": params,
            "lr": tier_lrs[tier],
            "weight_decay": weight_decay if do_decay else 0.0,
        })

    return optim.AdamW(param_groups)


def make_phase2_scheduler(optimizer, total_ft_epochs, ft_warmup_epochs=0, eta_min_ratio=0.01):
    """Cosine decay with optional linear warmup at Phase 2 start to avoid unfreezing shock."""
    total_ft_epochs = max(1, total_ft_epochs)
    if ft_warmup_epochs <= 0:
        return optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=total_ft_epochs, eta_min=1e-7)

    warmup_steps = min(ft_warmup_epochs, total_ft_epochs)

    def lr_lambda(step_idx):
        if step_idx < warmup_steps:
            return 0.1 + 0.9 * (step_idx + 1) / warmup_steps
        progress = (step_idx - warmup_steps) / max(1, total_ft_epochs - warmup_steps)
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))
        return eta_min_ratio + (1.0 - eta_min_ratio) * cosine

    return optim.lr_scheduler.LambdaLR(optimizer, lr_lambda=lr_lambda)


def balance_subjects_by_depth(valid_ids, valid_labels, valid_depths, balance_ratio, seed=42):
    """
    Keep ALL valid Healthy Control (HC=0) subjects and sample PD (1) subjects
    stratified across scan-depth bins so PD and HC match depth distribution without bias.
    """
    rng = np.random.RandomState(seed)
    hc_indices = [i for i, lbl in enumerate(valid_labels) if lbl == 0]
    pd_indices = [i for i, lbl in enumerate(valid_labels) if lbl == 1]

    target_pd = min(len(pd_indices), max(1, int(round(len(hc_indices) * balance_ratio))))
    if target_pd == len(pd_indices):
        return valid_ids, valid_labels

    bins = [0, 20, 40, 80, 120, 100000]
    hc_bins = np.digitize([valid_depths[i] for i in hc_indices], bins)
    pd_bins = np.digitize([valid_depths[i] for i in pd_indices], bins)

    selected_pd = []
    remaining_pd = []
    for b in sorted(set(hc_bins) | set(pd_bins)):
        pd_in_bin = [idx for idx, pb in zip(pd_indices, pd_bins) if pb == b]
        rng.shuffle(pd_in_bin)
        hc_count_bin = int(np.sum(hc_bins == b))
        quota = min(len(pd_in_bin), int(round(hc_count_bin * balance_ratio)))
        selected_pd.extend(pd_in_bin[:quota])
        remaining_pd.extend(pd_in_bin[quota:])

    if len(selected_pd) < target_pd:
        rng.shuffle(remaining_pd)
        selected_pd.extend(remaining_pd[:target_pd - len(selected_pd)])
    elif len(selected_pd) > target_pd:
        rng.shuffle(selected_pd)
        selected_pd = selected_pd[:target_pd]

    keep_indices = sorted(hc_indices + selected_pd)
    bal_ids = [valid_ids[i] for i in keep_indices]
    bal_labels = [valid_labels[i] for i in keep_indices]
    return bal_ids, bal_labels


_IMAGENET_STATS_CACHE = {}


def _get_imagenet_stats(device):
    key = str(device)
    if key not in _IMAGENET_STATS_CACHE:
        mean = torch.tensor([0.485, 0.456, 0.406], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        std = torch.tensor([0.229, 0.224, 0.225], device=device, dtype=torch.float32).view(1, 3, 1, 1)
        _IMAGENET_STATS_CACHE[key] = (mean, std)
    return _IMAGENET_STATS_CACHE[key]


def _apply_random_rotation(x, angles_rad):
    cos_a = torch.cos(angles_rad)
    sin_a = torch.sin(angles_rad)
    zeros = torch.zeros_like(angles_rad)
    theta = torch.stack([
        torch.stack([cos_a, -sin_a, zeros], dim=-1),
        torch.stack([sin_a, cos_a, zeros], dim=-1),
    ], dim=1)
    grid = F.affine_grid(theta, x.shape, align_corners=False)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)


def prepare_batch_tensors(x_batch, device, is_train=False):
    """
    Transfer uint8 [B, K, 3, H, W] (or [B, 3, H, W]) to device and run
    vectorized augmentation + ImageNet normalization instead of slow per-slice PIL ops.
    """
    if x_batch.dtype != torch.uint8:
        return x_batch.to(device, non_blocking=(device.type == "cuda"))

    orig_shape = x_batch.shape
    is_5d = (x_batch.ndim == 5)
    x_cpu = x_batch.view(orig_shape[0] * orig_shape[1], orig_shape[2], orig_shape[3], orig_shape[4]) if is_5d else x_batch
    n = x_cpu.shape[0]
    on_tpu = is_xla_device(device) or (device.type == "tpu")

    if on_tpu and is_train and n > 0:
        # Run bilinear grid_sample on CPU so XLA/TPU keeps a pure static Conv/MatMul graph
        x_cpu_f = x_cpu.float().div_(255.0)
        angles = (torch.rand(n) * 14.0 - 7.0) * (math.pi / 180.0)
        x_cpu_f = _apply_random_rotation(x_cpu_f, angles)
        x = x_cpu_f.to(device)
    else:
        x = x_cpu.to(device, non_blocking=(device.type == "cuda")).float().div_(255.0)

    if is_train and n > 0:
        # Random horizontal flip (p=0.5 per slice)
        flip_mask = torch.rand(n, 1, 1, 1, device=device) < 0.5
        x = torch.where(flip_mask, torch.flip(x, dims=[-1]), x)

        if not on_tpu:
            angles = (torch.rand(n, device=device) * 14.0 - 7.0) * (math.pi / 180.0)
            x = _apply_random_rotation(x, angles)

        # Random brightness & contrast jitter (±0.08)
        bright = 1.0 + (torch.rand(n, 1, 1, 1, device=device) * 0.16 - 0.08)
        x = (x * bright).clamp_(0.0, 1.0)
        contrast = 1.0 + (torch.rand(n, 1, 1, 1, device=device) * 0.16 - 0.08)
        slice_mean = x.mean(dim=(-3, -2, -1), keepdim=True)
        x = (x * contrast + (1.0 - contrast) * slice_mean).clamp_(0.0, 1.0)

    mean, std = _get_imagenet_stats(device)
    x = (x - mean) / std

    if is_5d:
        x = x.view(orig_shape)
    return x


def eval_dataset_probs(model, ds, device, criterion=None, use_tta=True, batch_size=16):
    """Evaluate a dataset at the patient/volume level in batches (supports ViewAttention 5D & mean-logit 4D)."""
    model.eval()
    probs_list, targets_list = [], []
    loss_sum = 0.0
    autocast_ctx, _ = get_amp_tools(device)
    uses_bag = getattr(model, "use_view_attention", False)

    if getattr(ds, "bag_mode", False):
        loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=0, pin_memory=(device.type == "cuda"))
        with torch.no_grad():
            for x_bag_raw, y_b in loader:
                x_bag = prepare_batch_tensors(x_bag_raw, device, is_train=False)
                y_dev = y_b.to(device, non_blocking=True)
                bsz, k_views, c, h, w = x_bag.shape
                with autocast_ctx():
                    if uses_bag:
                        outputs = model(x_bag)  # [B, 2]
                        if use_tta:
                            outputs = 0.5 * (outputs + model(torch.flip(x_bag, dims=[-1])))
                        if criterion is not None:
                            loss_sum += criterion(outputs, y_dev).item() * bsz
                        probs = torch.softmax(outputs.float(), dim=1)[:, 1]
                    else:
                        x_flat = x_bag.view(bsz * k_views, c, h, w)
                        outputs = model(x_flat)
                        if use_tta:
                            outputs = 0.5 * (outputs + model(torch.flip(x_flat, dims=[-1])))
                        outputs = outputs.view(bsz, k_views, 2)
                        if criterion is not None:
                            loss_sum += criterion(outputs.mean(dim=1), y_dev).item() * bsz
                        probs = torch.softmax(outputs.float(), dim=2).mean(dim=1)[:, 1]

                probs_list.extend(probs.cpu().tolist())
                targets_list.extend(y_b.tolist())
                sync_accelerator(device)
    else:
        with torch.no_grad():
            for i in range(len(ds)):
                vol_raw, y_t = ds.get_volume_triplets(i)
                vol_t = prepare_batch_tensors(vol_raw, device, is_train=False)
                with autocast_ctx():
                    if uses_bag:
                        bag_in = vol_t.unsqueeze(0)
                        outputs = model(bag_in)
                        if use_tta:
                            outputs = 0.5 * (outputs + model(torch.flip(bag_in, dims=[-1])))
                        if criterion is not None:
                            loss_sum += criterion(outputs, y_t.unsqueeze(0).to(device)).item()
                        probs = torch.softmax(outputs.float(), dim=1).squeeze(0)
                    else:
                        outputs = model(vol_t)
                        if use_tta:
                            outputs = 0.5 * (outputs + model(torch.flip(vol_t, dims=[-1])))
                        if criterion is not None:
                            loss_sum += criterion(outputs.mean(dim=0, keepdim=True), y_t.unsqueeze(0).to(device)).item()
                        probs = torch.softmax(outputs.float(), dim=1).mean(dim=0)
                probs_list.append(probs[1].item())
                targets_list.append(y_t.item())

    avg_loss = loss_sum / max(1, len(ds))
    return np.array(probs_list), np.array(targets_list), avg_loss


def calibrate_threshold(probs, targets, symmetric=False):
    """Pick threshold maximising Balanced Accuracy and worst-class floor without collapse."""
    best_thresh, best_score = 0.50, -1.0
    for th in np.linspace(0.30, 0.75, 46):
        preds = (probs >= th).astype(int)
        rec = recall_score(targets, preds, zero_division=0)
        spec = calculate_specificity(targets, preds)
        bal = balanced_accuracy_score(targets, preds)
        if symmetric:
            score = bal + 0.25 * min(rec, spec)
        else:
            score = bal + 0.15 * rec + 0.20 * min(rec, spec)
        if score > best_score:
            best_score = score
            best_thresh = float(th)
    return best_thresh, float(best_score)


def train_single_fold(
    train_ids, val_ids, labels_dict, data_dir, cache_dir,
    device, epochs, batch_size, warmup_epochs, early_stop,
    num_workers, mixup_alpha, view_mode, ckpt_path,
    arch="convnext_tiny", fold_label="Fold 1", unfreeze_blocks="stage4", drop_path_rate=0.2,
    backbone_lr=2e-5, head_lr=1e-4, weight_decay=5e-2,
    ft_warmup_epochs=0, pd_loss_weight=1.15, focal_gamma=0.0,
    use_view_attention=False, llrd_mid_mult=0.25, memory_cache=None,
):
    fold_t0 = time.time()
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    train_ds = MRISliceDataset(
        train_ids, labels_dict, data_dir=data_dir, cache_dir=cache_dir,
        is_train=True, bag_mode=True, view_mode=view_mode,
        memory_cache=memory_cache, raw_uint8=True,
    )
    val_ds = MRISliceDataset(
        val_ids, labels_dict, data_dir=data_dir, cache_dir=cache_dir,
        is_train=False, bag_mode=True, view_mode=view_mode,
        memory_cache=memory_cache, raw_uint8=True,
    )

    sample_labels = [train_ds.get_sample_label(i) for i in range(len(train_ds))]
    class_counts  = np.bincount(sample_labels)
    sample_weights = torch.DoubleTensor([1.0 / class_counts[lbl] for lbl in sample_labels])
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    # When slice bags are preloaded in RAM, num_workers=0 eliminates process-spawn & pickling overhead
    loader_workers = 0 if memory_cache is not None else num_workers
    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        sampler=sampler,
        num_workers=loader_workers,
        pin_memory=(device.type == "cuda"),
        persistent_workers=(loader_workers > 0),
    )

    model = build_model(
        num_classes=2,
        pretrained=True,
        device=device,
        arch=arch,
        dropout_rate=0.5,
        drop_path_rate=drop_path_rate,
        use_view_attention=use_view_attention,
    )
    configure_trainable_layers(model, phase=1, unfreeze_blocks=unfreeze_blocks)

    criterion = build_criterion(
        device=device,
        pd_loss_weight=pd_loss_weight,
        label_smoothing=0.05,
        focal_gamma=focal_gamma,
    )

    optimizer = make_optimizer(
        model, backbone_lr=0.0, head_lr=5e-4,
        weight_decay=weight_decay, unfreeze_blocks=unfreeze_blocks, llrd_mid_mult=llrd_mid_mult,
    )
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    autocast_ctx, scaler = get_amp_tools(device)
    uses_bag = getattr(model, "use_view_attention", False)

    history = {"train_loss": [], "train_bal_acc": [], "val_loss": [], "val_bal_acc": [], "unfreeze_epoch": None}
    best_val_metric = -1.0
    best_val_auc = 0.0
    best_state_cpu = None
    no_improve_count = 0
    unfreeze_done = False

    print(f"\n[{fold_label}] {arch} (attn={uses_bag}) | Train={len(train_ds)} | Val={len(val_ds)} | Phase 1 warmup={warmup_epochs}ep")
    for epoch in range(1, epochs + 1):
        ep_t0 = time.time()
        if epoch == warmup_epochs + 1 and not unfreeze_done:
            print(
                f"  >>> Epoch {epoch}: Phase 2 — Fine-tuning {arch} ({unfreeze_blocks}, llrd={llrd_mid_mult}x) "
                f"(backbone_lr={backbone_lr:.1e}, head_lr={head_lr:.1e}, ft_warmup={ft_warmup_epochs}ep)"
            )
            configure_trainable_layers(model, phase=2, unfreeze_blocks=unfreeze_blocks)
            optimizer = make_optimizer(
                model, backbone_lr=backbone_lr, head_lr=head_lr,
                weight_decay=weight_decay, unfreeze_blocks=unfreeze_blocks, llrd_mid_mult=llrd_mid_mult,
            )
            scheduler = make_phase2_scheduler(
                optimizer,
                total_ft_epochs=max(1, epochs - warmup_epochs),
                ft_warmup_epochs=ft_warmup_epochs,
            )
            unfreeze_done = True
            history["unfreeze_epoch"] = epoch
            no_improve_count = 0

        model.train()
        freeze_batchnorm(model)
        running_loss = 0.0
        all_preds, all_targets = [], []

        for x_bag_raw, y_b in train_loader:
            x_bag = prepare_batch_tensors(x_bag_raw, device, is_train=True)
            y_b_dev = y_b.to(device, non_blocking=True)
            bsz, k_slices = x_bag.shape[0], x_bag.shape[1]

            if mixup_alpha > 0.0 and bsz > 1:
                lam_val = float(np.random.beta(mixup_alpha, mixup_alpha))
                lam_t = torch.tensor(lam_val, device=device, dtype=torch.float32)
                perm = torch.randperm(bsz, device=device)
                x_mixed = lam_t * x_bag + (1.0 - lam_t) * x_bag[perm]
                y_a, y_b_perm = y_b_dev, y_b_dev[perm]
            else:
                lam_t = None
                x_mixed = x_bag
                y_a, y_b_perm = y_b_dev, y_b_dev

            optimizer.zero_grad(set_to_none=True)
            with autocast_ctx():
                if uses_bag:
                    bag_logits = model(x_mixed)
                else:
                    flat_out = model(x_mixed.view(bsz * k_slices, 3, 224, 224))
                    bag_logits = flat_out.view(bsz, k_slices, 2).mean(dim=1)
                if lam_t is not None:
                    loss = lam_t * criterion(bag_logits, y_a) + (1.0 - lam_t) * criterion(bag_logits, y_b_perm)
                else:
                    loss = criterion(bag_logits, y_a)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                step_optimizer(optimizer, device)

            running_loss += loss.item() * bsz
            all_preds.extend(torch.argmax(bag_logits.detach(), dim=1).cpu().numpy())
            all_targets.extend(y_b.numpy())

        scheduler.step()
        epoch_train_loss = running_loss / len(train_ds)
        epoch_train_bal_acc = balanced_accuracy_score(all_targets, all_preds) * 100.0

        val_probs, val_targets, epoch_val_loss = eval_dataset_probs(model, val_ds, device, criterion=criterion, use_tta=True)
        val_preds = (val_probs >= 0.50).astype(int)
        epoch_val_bal_acc = balanced_accuracy_score(val_targets, val_preds) * 100.0
        val_auc = roc_auc_score(val_targets, val_probs)
        val_rec = recall_score(val_targets, val_preds, zero_division=0)
        val_spec = calculate_specificity(val_targets, val_preds)

        history["train_loss"].append(epoch_train_loss)
        history["train_bal_acc"].append(epoch_train_bal_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_bal_acc"].append(epoch_val_bal_acc)

        phase_tag = "FT" if unfreeze_done else "WU"
        print(
            f"  [{phase_tag}] Ep {epoch:02d}/{epochs:02d} ({time.time() - ep_t0:4.1f}s) | "
            f"TrLoss {epoch_train_loss:.3f} Bal {epoch_train_bal_acc:4.1f}% | "
            f"ValLoss {epoch_val_loss:.3f} Bal {epoch_val_bal_acc:4.1f}% | "
            f"AUC {val_auc:.3f} Rec {val_rec:.2f} Spec {val_spec:.2f}"
        )

        val_metric = (val_auc * 100.0) + (0.5 * epoch_val_bal_acc)
        if val_metric >= best_val_metric:
            best_val_metric = val_metric
            best_val_auc = val_auc
            # Keep best weights in CPU RAM so Drive/disk isn't written mid-fold
            best_state_cpu = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= early_stop and unfreeze_done:
                print(f"  >>> Early stopping at epoch {epoch}")
                break

    if best_state_cpu is not None:
        torch.save(best_state_cpu, ckpt_path)
        model.load_state_dict({k: v.to(device) for k, v in best_state_cpu.items()})
        sync_accelerator(device)
    else:
        torch.save({k: v.detach().cpu() for k, v in model.state_dict().items()}, ckpt_path)

    oof_probs, oof_targets, _ = eval_dataset_probs(model, val_ds, device, use_tta=True)
    print(f"  >>> Fold finished in {time.time() - fold_t0:.1f}s | Best Val AUC={best_val_auc:.4f}")
    return oof_probs, oof_targets, best_val_auc, history


def load_clean_subjects(data_dir, min_depth):
    manifest = pd.read_csv(find_manifest_csv())
    diag_map = {str(r["subject_id"]): (1 if "Parkinson" in str(r["diagnosis"]) else 0) for _, r in manifest.iterrows()}
    reader = sitk.ImageFileReader()
    valid_ids, valid_labels, valid_depths = [], [], []
    for p in sorted(Path(data_dir).glob("*_prep.nii.gz")):
        sub = p.name.replace("_prep.nii.gz", "")
        if sub not in diag_map:
            continue
        try:
            reader.SetFileName(str(p))
            reader.ReadImageInformation()
            d_min = min(reader.GetSize())
            if d_min >= min_depth:
                valid_ids.append(sub)
                valid_labels.append(diag_map[sub])
                valid_depths.append(d_min)
        except Exception:
            continue
    return valid_ids, valid_labels, valid_depths


def train_and_evaluate(
    epochs                = 22,
    batch_size            = 8,
    seed                  = 42,
    early_stop            = 6,
    warmup_epochs         = 8,
    data_dir              = None,
    cache_dir             = None,
    output_dir            = None,
    num_workers           = 2,
    rebuild_splits        = False,
    arch                  = "convnext_tiny",
    mixup_alpha           = 0.0,
    min_depth             = 80,
    view_mode             = "ortho",
    cv_folds              = 5,
    unfreeze_stage3       = False,
    unfreeze_blocks       = "stage4",
    drop_path_rate        = 0.2,
    balance_ratio         = None,
    backbone_lr           = 2e-5,
    head_lr               = 1e-4,
    weight_decay          = 5e-2,
    ft_warmup_epochs      = 0,
    pd_loss_weight        = 1.15,
    focal_gamma           = 0.0,
    symmetric_thresh      = False,
    save_fold_checkpoints = False,
    use_view_attention    = False,
    llrd_mid_mult         = 0.25,
):
    if arch not in NeuroLensBackbone.SUPPORTED_ARCHS:
        raise ValueError(f"Unsupported architecture '{arch}'. Choose from {NeuroLensBackbone.SUPPORTED_ARCHS}.")
    if unfreeze_stage3:
        unfreeze_blocks = "stage3_4"

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_training_device()
    print(f"\nUsing device: {device} | Arch: {arch} | View: {view_mode} | min_depth={min_depth} | CV folds={cv_folds}")
    if device.type == "cpu":
        print("WARNING: Running on CPU! In Google Colab, select Runtime -> Change runtime type -> T4 GPU or v5e-1 TPU for ~20-50x faster training.")
    print(
        f"Config: {epochs} epochs | batch={batch_size} | warmup={warmup_epochs} | ft_warmup={ft_warmup_epochs} | "
        f"early_stop={early_stop} | blocks={unfreeze_blocks} | llrd_mid={llrd_mid_mult}x | "
        f"backbone_lr={backbone_lr:.1e} | head_lr={head_lr:.1e} | wd={weight_decay} | "
        f"mixup={mixup_alpha} | drop_path={drop_path_rate} | view_attn={use_view_attention}"
    )

    out_root = Path(output_dir) if output_dir else (BASE_DIR / "data")
    plots_dir = out_root / "plots"
    best_model_path = out_root / f"best_{arch}.pth"
    metrics_csv_path = out_root / "midsem_test_metrics.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    resolved_data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
    cache_name = f"{view_mode}_cache_d{min_depth}"
    default_cache = Path(f"/content/{cache_name}") if Path("/content").exists() else (resolved_data_dir.parent / cache_name)
    resolved_cache_dir = Path(cache_dir) if cache_dir else default_cache

    if cv_folds > 1:
        valid_ids, valid_labels, valid_depths = load_clean_subjects(resolved_data_dir, min_depth)
        if len(valid_ids) < 20:
            raise FileNotFoundError(f"Only {len(valid_ids)} subjects with min_depth>={min_depth} found in '{resolved_data_dir}'.")

        print(f"Found {len(valid_ids)} subjects with min_depth>={min_depth} (PD={sum(valid_labels)}, HC={len(valid_labels)-sum(valid_labels)})")
        if balance_ratio is not None:
            valid_ids, valid_labels = balance_subjects_by_depth(
                valid_ids, valid_labels, valid_depths, balance_ratio=balance_ratio, seed=seed
            )
            print(
                f"Depth-stratified balanced dataset (ratio={balance_ratio}): "
                f"{len(valid_ids)} subjects (PD={sum(valid_labels)}, HC={len(valid_labels)-sum(valid_labels)})"
            )

        labels_dict = dict(zip(valid_ids, valid_labels))
        memory_cache = preload_slice_cache(valid_ids, resolved_data_dir, resolved_cache_dir, view_mode=view_mode)

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        all_oof_probs, all_oof_targets = [], []
        fold_aucs = []
        best_fold_auc = -1.0
        best_history = None
        fold_models_dir = out_root / "fold_models"
        if save_fold_checkpoints:
            fold_models_dir.mkdir(parents=True, exist_ok=True)
        tmp_dir = Path(tempfile.gettempdir())

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(valid_ids, valid_labels), 1):
            tr_ids = [valid_ids[i] for i in tr_idx]
            va_ids = [valid_ids[i] for i in va_idx]
            fold_ckpt = (
                fold_models_dir / f"{arch}_fold{fold_idx}.pth"
                if save_fold_checkpoints
                else tmp_dir / f"_tmp_fold{fold_idx}_{arch}.pth"
            )
            f_probs, f_targets, f_auc, f_hist = train_single_fold(
                tr_ids, va_ids, labels_dict, resolved_data_dir, resolved_cache_dir,
                device, epochs, batch_size, warmup_epochs, early_stop,
                num_workers, mixup_alpha, view_mode, fold_ckpt,
                arch=arch, fold_label=f"Fold {fold_idx}/{cv_folds}",
                unfreeze_blocks=unfreeze_blocks, drop_path_rate=drop_path_rate,
                backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay,
                ft_warmup_epochs=ft_warmup_epochs, pd_loss_weight=pd_loss_weight,
                focal_gamma=focal_gamma, use_view_attention=use_view_attention,
                llrd_mid_mult=llrd_mid_mult, memory_cache=memory_cache,
            )
            all_oof_probs.append(f_probs)
            all_oof_targets.append(f_targets)
            fold_aucs.append(f_auc)
            print(f"  --> Fold {fold_idx} Best Val AUC: {f_auc:.4f}")
            if f_auc >= best_fold_auc:
                best_fold_auc = f_auc
                best_history = f_hist
                torch.save(torch.load(fold_ckpt, map_location="cpu"), best_model_path)
                if HAS_ALT_DIR and arch == "convnext_tiny" and best_model_path.resolve() != ALT_MODEL.resolve():
                    torch.save(torch.load(fold_ckpt, map_location="cpu"), ALT_MODEL)
            if not save_fold_checkpoints and fold_ckpt.exists():
                fold_ckpt.unlink()

        print(f"\nFold Val AUCs: {[round(float(x), 4) for x in fold_aucs]} | Mean={np.mean(fold_aucs):.4f} ± {np.std(fold_aucs):.4f}")
        eval_probs = np.concatenate(all_oof_probs)
        eval_targets = np.concatenate(all_oof_targets)
        best_thresh, best_score = calibrate_threshold(eval_probs, eval_targets, symmetric=symmetric_thresh)
        history = best_history
        eval_title = f"NEUROLENS AI ({arch.upper()}) — {cv_folds}-FOLD OOF ({len(eval_targets)} SUBJECTS)"
    else:
        splits = create_patient_level_splits(data_dir=resolved_data_dir, out_json=SPLITS_JSON, min_depth=min_depth, seed=seed)
        train_ids, val_ids, test_ids = splits["train"], splits["val"], splits["test"]
        memory_cache = preload_slice_cache(train_ids + val_ids + test_ids, resolved_data_dir, resolved_cache_dir, view_mode=view_mode)
        val_probs, val_targets, _, history = train_single_fold(
            train_ids, val_ids, splits["labels"], resolved_data_dir, resolved_cache_dir,
            device, epochs, batch_size, warmup_epochs, early_stop,
            num_workers, mixup_alpha, view_mode, best_model_path,
            arch=arch, fold_label="Single Split",
            unfreeze_blocks=unfreeze_blocks, drop_path_rate=drop_path_rate,
            backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay,
            ft_warmup_epochs=ft_warmup_epochs, pd_loss_weight=pd_loss_weight,
            focal_gamma=focal_gamma, use_view_attention=use_view_attention,
            llrd_mid_mult=llrd_mid_mult, memory_cache=memory_cache,
        )
        best_thresh, best_score = calibrate_threshold(val_probs, val_targets, symmetric=symmetric_thresh)
        model = build_model(
            num_classes=2, pretrained=False, device=device, arch=arch,
            dropout_rate=0.5, drop_path_rate=drop_path_rate, use_view_attention=use_view_attention,
        )
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        test_ds = MRISliceDataset(test_ids, splits["labels"], data_dir=resolved_data_dir, cache_dir=resolved_cache_dir, is_train=False, bag_mode=True, view_mode=view_mode, memory_cache=memory_cache, raw_uint8=True)
        eval_probs, eval_targets, _ = eval_dataset_probs(model, test_ds, device, use_tta=True)
        eval_title = f"NEUROLENS AI ({arch.upper()}) — TEST EVALUATION ({len(eval_targets)} SUBJECTS)"

    print(f"\nOptimal Decision Threshold: {best_thresh:.3f}  (score={best_score:.3f})")
    eval_preds = (eval_probs >= best_thresh).astype(int)

    acc     = accuracy_score(eval_targets, eval_preds)
    prec    = precision_score(eval_targets, eval_preds, zero_division=0)
    rec     = recall_score(eval_targets, eval_preds, zero_division=0)
    spec    = calculate_specificity(eval_targets, eval_preds)
    f1      = f1_score(eval_targets, eval_preds, zero_division=0)
    bal_acc = balanced_accuracy_score(eval_targets, eval_preds)
    auc     = roc_auc_score(eval_targets, eval_probs)
    cm      = confusion_matrix(eval_targets, eval_preds, labels=[0, 1])

    print("\n" + "=" * 68)
    print(f"  {eval_title}")
    print("=" * 68)
    print(f"  Accuracy:             {acc     * 100:.2f}%  ({int(round(acc * len(eval_targets)))}/{len(eval_targets)} subjects correct)")
    print(f"  Precision:            {prec    * 100:.2f}%")
    print(f"  Recall (Sensitivity): {rec     * 100:.2f}%  ← catch all PD patients")
    print(f"  Specificity:          {spec    * 100:.2f}%  ← correctly ID healthy subjects")
    print(f"  Balanced Accuracy:    {bal_acc * 100:.2f}%")
    print(f"  F1 Score:             {f1:.4f}")
    print(f"  ROC-AUC:              {auc:.4f}")
    print(f"  Decision Threshold:   {best_thresh:.3f}")
    print("\nConfusion Matrix:")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
    print("=" * 68)

    metrics_df = pd.DataFrame([{
        "Architecture": arch,
        "Accuracy": acc, "Precision": prec, "Recall_Sensitivity": rec,
        "Specificity": spec, "Balanced_Accuracy": bal_acc,
        "F1_Score": f1, "ROC_AUC": auc, "Threshold": best_thresh
    }])
    metrics_df.to_csv(metrics_csv_path, index=False)
    if HAS_ALT_DIR and metrics_csv_path.resolve() != ALT_METRICS.resolve():
        metrics_df.to_csv(ALT_METRICS, index=False)
    print(f"Metrics saved to {metrics_csv_path} | Best model: {best_model_path}")

    plot_training_curves(history, plots_dir=plots_dir, title_prefix=arch)
    plot_confusion_matrix_heatmap(cm, plots_dir=plots_dir, title=f"④ {arch} Confusion Matrix")
    return metrics_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroLens AI on 2.5D MRI bags.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to nifti_processed directory")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory for cached .npy slice bags")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save model, metrics, and plots")
    parser.add_argument("--arch", type=str, default="convnext_tiny", choices=list(NeuroLensBackbone.SUPPORTED_ARCHS))
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop", type=int, default=6)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--ft-warmup-epochs", type=int, default=0, help="Linear LR warmup epochs at Phase 2 start")
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--min-depth", type=int, default=80)
    parser.add_argument("--balance-ratio", type=float, default=None, help="Keep all HC and sample ratio*HC PD subjects")
    parser.add_argument("--view-mode", type=str, default="ortho", choices=["ortho", "axial"])
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--unfreeze-stage3", action="store_true", help="Alias for --unfreeze-blocks stage3_4")
    parser.add_argument("--unfreeze-blocks", type=str, default="stage4", choices=["last1", "last2", "stage4", "llrd", "stage3_4"])
    parser.add_argument("--llrd-mid-mult", type=float, default=0.25, help="LR multiplier for mid-level layers in LLRD")
    parser.add_argument("--backbone-lr", type=float, default=2e-5)
    parser.add_argument("--head-lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--drop-path-rate", type=float, default=0.2, help="Stochastic depth drop path rate")
    parser.add_argument("--pd-loss-weight", type=float, default=1.15, help="Class weight for PD in loss")
    parser.add_argument("--focal-gamma", type=float, default=0.0, help="Focal loss gamma (0.0 = standard CrossEntropy)")
    parser.add_argument("--symmetric-thresh", action="store_true", help="Use symmetric threshold calibration without Recall bias")
    parser.add_argument("--use-view-attention", action="store_true", help="Enable learnable attention weighting across MRI views")
    parser.add_argument("--save-fold-checkpoints", action="store_true", help="Keep all K fold checkpoints for CV bagging")
    parser.add_argument("--rebuild-splits", action="store_true")
    args = parser.parse_args()

    train_and_evaluate(
        epochs                = args.epochs,
        batch_size            = args.batch_size,
        seed                  = args.seed,
        early_stop            = args.early_stop,
        warmup_epochs         = args.warmup_epochs,
        data_dir              = args.data_dir,
        cache_dir             = args.cache_dir,
        output_dir            = args.output_dir,
        num_workers           = args.num_workers,
        rebuild_splits        = args.rebuild_splits,
        arch                  = args.arch,
        mixup_alpha           = args.mixup_alpha,
        min_depth             = args.min_depth,
        view_mode             = args.view_mode,
        cv_folds              = args.cv_folds,
        unfreeze_stage3       = args.unfreeze_stage3,
        unfreeze_blocks       = args.unfreeze_blocks,
        drop_path_rate        = args.drop_path_rate,
        balance_ratio         = args.balance_ratio,
        backbone_lr           = args.backbone_lr,
        head_lr               = args.head_lr,
        weight_decay          = args.weight_decay,
        ft_warmup_epochs      = args.ft_warmup_epochs,
        pd_loss_weight        = args.pd_loss_weight,
        focal_gamma           = args.focal_gamma,
        symmetric_thresh      = args.symmetric_thresh,
        save_fold_checkpoints = args.save_fold_checkpoints,
        use_view_attention    = args.use_view_attention,
        llrd_mid_mult         = args.llrd_mid_mult,
    )
