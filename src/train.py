import os
import sys
import json
import time
import argparse
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, balanced_accuracy_score, roc_auc_score
)

from src.dataset import MRISliceDataset, create_patient_level_splits
from src.model import build_model

# ─────────────────────────────────────────────────────────────────────────────
# Output paths (works from both d:/SEM5_EDI and d:/EDI_PPMI_dataset)
# ─────────────────────────────────────────────────────────────────────────────
BASE_DIR      = Path(__file__).resolve().parent.parent
PLOTS_DIR     = BASE_DIR / "data" / "plots"
BEST_MODEL    = BASE_DIR / "data" / "best_resnet18.pth"
METRICS_CSV   = BASE_DIR / "data" / "midsem_test_metrics.csv"
SPLITS_JSON   = BASE_DIR / "data" / "dataset_splits.json"

# Mirror paths for d:/EDI_PPMI_dataset (kept in sync only when that drive exists)
ALT_ROOT      = Path("d:/EDI_PPMI_dataset")
HAS_ALT_DIR   = ALT_ROOT.exists()
ALT_PLOTS     = ALT_ROOT / "data" / "plots"
ALT_METRICS   = ALT_ROOT / "data" / "midsem_test_metrics.csv"
ALT_MODEL     = ALT_ROOT / "data" / "best_resnet18.pth"
ALT_SPLITS    = ALT_ROOT / "data" / "dataset_splits.json"

PLOTS_DIR.mkdir(parents=True, exist_ok=True)
if HAS_ALT_DIR:
    ALT_PLOTS.mkdir(parents=True, exist_ok=True)


def calculate_specificity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp + 1e-8)


def save_plot(fig, name, plots_dir=PLOTS_DIR):
    """Save plot to output directory (and alt directory if present) at 300 DPI."""
    Path(plots_dir).mkdir(parents=True, exist_ok=True)
    fig.savefig(Path(plots_dir) / name, dpi=300, bbox_inches="tight")
    if HAS_ALT_DIR and Path(plots_dir).resolve() != ALT_PLOTS.resolve():
        fig.savefig(ALT_PLOTS / name, dpi=300, bbox_inches="tight")


def plot_training_curves(history, plots_dir=PLOTS_DIR):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#07090e")
    for ax in axes:
        ax.set_facecolor("#07090e")

    # Loss
    axes[0].plot(epochs, history["train_loss"], color="#3b82f6", lw=2.5, marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   color="#8b5cf6", lw=2.5, marker="s", ls="--", label="Val Loss")
    axes[0].set_title("① Training vs Validation Loss", color="#f8fafc", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#94a3b8")
    axes[0].set_ylabel("Cross-Entropy Loss", color="#94a3b8")
    axes[0].tick_params(colors="#94a3b8")
    axes[0].grid(True, color="#1e293b", ls=":")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    # Balanced Accuracy
    axes[1].plot(epochs, history["train_bal_acc"], color="#10b981", lw=2.5, marker="o", label="Train Balanced Acc (%)")
    axes[1].plot(epochs, history["val_bal_acc"],   color="#06b6d4", lw=2.5, marker="s", ls="--", label="Val Balanced Acc (%)")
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
    print(f"Saved training curves.")


def plot_confusion_matrix_heatmap(cm, plots_dir=PLOTS_DIR):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#07090e")
    ax.set_facecolor("#07090e")

    cax = ax.imshow(cm, cmap="Blues", interpolation="nearest")
    fig.colorbar(cax)

    labels = ["Healthy Control", "Parkinson's"]
    ax.set_xticks([0, 1]);  ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="#f8fafc", fontsize=10, fontweight="bold")
    ax.set_yticklabels(labels, color="#f8fafc", fontsize=10, fontweight="bold")

    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#cbd5e1",
                    fontsize=16, fontweight="bold")

    ax.set_title("④ ResNet18 Confusion Matrix (Test Set)", color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label", color="#94a3b8")
    ax.set_ylabel("True Clinical Label", color="#94a3b8")

    plt.tight_layout()
    save_plot(fig, "plot4_confusion_matrix.png", plots_dir=plots_dir)
    save_plot(fig, "confusion_matrix.png", plots_dir=plots_dir)
    plt.close(fig)
    print("Saved confusion matrix plot.")


# ─────────────────────────────────────────────────────────────────────────────
# Main Training Function
# ─────────────────────────────────────────────────────────────────────────────
def make_optimizer(model, arch, backbone_lr, head_lr):
    """Differential learning rates with L2 regularization to prevent overfitting."""
    head_key = "classifier" if arch == "densenet121" else "fc"
    backbone_params = [
        p for n, p in model.backbone.named_parameters()
        if p.requires_grad and head_key not in n
    ]
    head_params = [
        p for n, p in model.backbone.named_parameters()
        if p.requires_grad and head_key in n
    ]
    return optim.AdamW([
        {"params": backbone_params, "lr": backbone_lr, "weight_decay": 2e-2},
        {"params": head_params,     "lr": head_lr,     "weight_decay": 2e-2},
    ])


def freeze_batchnorm(model):
    """Keep BatchNorm running stats frozen so small batches do not shift eval() calibration."""
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm2d, nn.BatchNorm1d)):
            m.eval()
            for p in m.parameters():
                p.requires_grad = False


def configure_trainable_layers(model, arch, phase):
    """Phase 1: train head only. Phase 2: unfreeze only final block convs + head (BNs stay frozen)."""
    head_key = "classifier" if arch == "densenet121" else "fc"
    if phase == 1:
        for n, p in model.backbone.named_parameters():
            p.requires_grad = (head_key in n)
    else:
        unfreeze_keys = ["denseblock4", "norm5", "classifier"] if arch == "densenet121" else ["layer4", "fc"]
        for n, p in model.backbone.named_parameters():
            p.requires_grad = any(n.startswith(k) for k in unfreeze_keys)
    freeze_batchnorm(model)


def train_and_evaluate(
    epochs         = 28,
    batch_size     = 16,
    seed           = 42,
    early_stop     = 8,
    warmup_epochs  = 6,
    data_dir       = None,
    cache_dir      = None,
    output_dir     = None,
    num_workers    = 2,
    rebuild_splits = False,
    arch           = "resnet18",
    mixup_alpha    = 0.0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device} | Arch: {arch}")
    print(f"Training config: {epochs} epochs | batch={batch_size} | warmup={warmup_epochs} | mixup={mixup_alpha} | early_stop={early_stop}")

    out_root = Path(output_dir) if output_dir else (BASE_DIR / "data")
    plots_dir = out_root / "plots"
    best_model_path = out_root / f"best_{arch}.pth"
    metrics_csv_path = out_root / "midsem_test_metrics.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ── Load or Rebuild Splits (use all valid >=25-slice subjects) ──────────
    from src.dataset import find_nifti_processed_dir
    resolved_data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
    default_cache = Path("/content/slice_cache_v4") if Path("/content").exists() else (resolved_data_dir.parent / "slice_cache_v4")
    resolved_cache_dir = Path(cache_dir) if cache_dir else default_cache

    splits_path = SPLITS_JSON if SPLITS_JSON.exists() else ALT_SPLITS
    splits = None
    if splits_path.exists() and not rebuild_splits:
        with open(splits_path, "r") as f:
            splits = json.load(f)
        if splits.get("version") != 4:
            print("Upgrading splits to v4 (min_depth=25 balanced eval + max train)...")
            splits = None

    if splits is None:
        splits = create_patient_level_splits(data_dir=resolved_data_dir, out_json=SPLITS_JSON, min_depth=25, seed=seed)
        splits["version"] = 4
        with open(SPLITS_JSON, "w") as f:
            json.dump(splits, f, indent=2)

    # ── Filter splits to subjects that actually exist on disk ─────────────────
    for split_name in ["train", "val", "test"]:
        orig = splits[split_name]
        kept = [s for s in orig if (resolved_data_dir / f"{s}_prep.nii.gz").exists()]
        missing = len(orig) - len(kept)
        if missing > 0:
            print(f"[WARNING] {split_name}: skipping {missing} missing NIfTI files (using {len(kept)}/{len(orig)}).")
        splits[split_name] = kept

    if len(splits["train"]) == 0 or len(splits["val"]) == 0 or len(splits["test"]) == 0:
        raise FileNotFoundError(
            f"Not enough preprocessed NIfTI files found in '{resolved_data_dir}'. "
            f"Found train={len(splits['train'])}, val={len(splits['val'])}, test={len(splits['test'])}."
        )

    # ── Datasets (fast cached slice bags) & Balanced Sampler ──────────────────
    train_ds = MRISliceDataset(splits["train"], splits["labels"], data_dir=resolved_data_dir, cache_dir=resolved_cache_dir, is_train=True, bag_mode=True)
    val_ds   = MRISliceDataset(splits["val"],   splits["labels"], data_dir=resolved_data_dir, cache_dir=resolved_cache_dir, is_train=False, bag_mode=True)
    test_ds  = MRISliceDataset(splits["test"],  splits["labels"], data_dir=resolved_data_dir, cache_dir=resolved_cache_dir, is_train=False, bag_mode=True)

    sample_labels = [train_ds.get_sample_label(i) for i in range(len(train_ds))]
    class_counts  = np.bincount(sample_labels)
    sample_weights = torch.DoubleTensor([1.0 / class_counts[lbl] for lbl in sample_labels])
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)

    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    print(
        f"Subjects — Train: {len(splits['train'])} (bagged 5-slice volumes) | "
        f"Val: {len(val_ds)} | Test: {len(test_ds)}"
    )

    # ── Model & Loss ──────────────────────────────────────────────────────────
    model = build_model(num_classes=2, pretrained=True, device=device, arch=arch, dropout_rate=0.5)
    configure_trainable_layers(model, arch=arch, phase=1)

    # Mild PD recall weightage (1.15) with balanced batches & label smoothing
    loss_weights = torch.tensor([1.0, 1.15], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=0.05)

    optimizer = make_optimizer(model, arch=arch, backbone_lr=0.0, head_lr=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs, eta_min=1e-6)

    history = {
        "train_loss": [], "train_bal_acc": [],
        "val_loss":   [], "val_bal_acc":   [],
        "unfreeze_epoch": None
    }

    best_val_metric  = -1.0
    no_improve_count = 0
    unfreeze_done    = False

    print(f"\nPhase 1 — Head-only training for {warmup_epochs} warmup epochs...")
    print("=" * 68)

    for epoch in range(1, epochs + 1):

        if epoch == warmup_epochs + 1 and not unfreeze_done:
            print(f"\n>>> Epoch {epoch}: Switching to Phase 2 — Gentle fine-tuning (BN frozen) <<<")
            configure_trainable_layers(model, arch=arch, phase=2)
            optimizer = make_optimizer(model, arch=arch, backbone_lr=5e-6, head_lr=5e-5)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-7
            )
            unfreeze_done = True
            history["unfreeze_epoch"] = epoch
            no_improve_count = 0
            print("=" * 68)

        # ── TRAIN (Volume Bag Pooling + Frozen BatchNorm) ──────────────────
        model.train()
        freeze_batchnorm(model)
        running_loss = 0.0
        all_preds, all_targets = [], []

        for x_bag, y_b in train_loader:
            x_bag, y_b = x_bag.to(device), y_b.to(device)
            bsz, k_slices = x_bag.shape[0], x_bag.shape[1]

            if mixup_alpha > 0.0 and bsz > 1:
                lam = float(np.random.beta(mixup_alpha, mixup_alpha))
                perm = torch.randperm(bsz, device=device)
                x_mixed = lam * x_bag + (1.0 - lam) * x_bag[perm]
                y_a, y_b_perm = y_b, y_b[perm]
            else:
                lam = 1.0
                x_mixed = x_bag
                y_a, y_b_perm = y_b, y_b

            optimizer.zero_grad()
            flat_out = model(x_mixed.view(bsz * k_slices, 3, 224, 224))
            bag_logits = flat_out.view(bsz, k_slices, 2).mean(dim=1)
            loss = lam * criterion(bag_logits, y_a) + (1.0 - lam) * criterion(bag_logits, y_b_perm)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * bsz
            preds = torch.argmax(bag_logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())

        scheduler.step()

        epoch_train_loss    = running_loss / len(train_ds)
        epoch_train_bal_acc = balanced_accuracy_score(all_targets, all_preds) * 100.0

        # ── VALIDATE (Volume Multi-Triplet Voting) ─────────────────────────
        model.eval()
        val_probs, val_targets_list = [], []
        val_loss_sum = 0.0
        with torch.no_grad():
            for i in range(len(val_ds)):
                vol_t, y_t = val_ds.get_volume_triplets(i)
                vol_t   = vol_t.to(device)
                outputs = model(vol_t)
                mean_logits = outputs.mean(dim=0, keepdim=True)
                val_loss_sum += criterion(mean_logits, y_t.unsqueeze(0).to(device)).item()
                probs   = torch.softmax(outputs, dim=1).mean(dim=0)
                val_probs.append(probs[1].item())
                val_targets_list.append(y_t.item())

        epoch_val_loss    = val_loss_sum / max(1, len(val_ds))
        val_preds         = [1 if p >= 0.50 else 0 for p in val_probs]
        epoch_val_bal_acc = balanced_accuracy_score(val_targets_list, val_preds) * 100.0
        val_auc           = roc_auc_score(val_targets_list, val_probs)
        val_f1            = f1_score(val_targets_list, val_preds, zero_division=0)
        val_rec           = recall_score(val_targets_list, val_preds, zero_division=0)
        val_spec          = calculate_specificity(val_targets_list, val_preds)

        history["train_loss"].append(epoch_train_loss)
        history["train_bal_acc"].append(epoch_train_bal_acc)
        history["val_loss"].append(epoch_val_loss)
        history["val_bal_acc"].append(epoch_val_bal_acc)

        phase_tag = "FT" if unfreeze_done else "WU"
        print(
            f"[{phase_tag}] Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {epoch_train_loss:.4f} BalAcc: {epoch_train_bal_acc:.1f}% | "
            f"Val Loss: {epoch_val_loss:.4f} BalAcc: {epoch_val_bal_acc:.1f}% | "
            f"AUC: {val_auc:.3f} | Rec: {val_rec:.2f} Spec: {val_spec:.2f}"
        )

        # ── Model Selection (prioritise ROC-AUC discrimination + BalAcc) ───
        val_metric = (val_auc * 100.0) + (0.5 * epoch_val_bal_acc)
        if val_metric >= best_val_metric:
            best_val_metric = val_metric
            torch.save(model.state_dict(), best_model_path)
            if HAS_ALT_DIR and best_model_path.resolve() != ALT_MODEL.resolve():
                torch.save(model.state_dict(), ALT_MODEL)
            print(f"    [SAVED] Best model updated (val_metric={val_metric:.2f})")
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= early_stop and unfreeze_done:
                print(f"\n>>> Early stopping triggered after {early_stop} epochs with no improvement.")
                break

    print("=" * 68)
    print("TRAINING COMPLETE! Running threshold calibration on validation set...")

    # ── Load Best Model ───────────────────────────────────────────────────────
    model.load_state_dict(torch.load(best_model_path, map_location=device))
    model.eval()

    # ── Threshold Calibration on Validation Set ───────────────────────────────
    val_probs, val_targets_list = [], []
    with torch.no_grad():
        for i in range(len(val_ds)):
            vol_t, y_t = val_ds.get_volume_triplets(i)
            vol_t = vol_t.to(device)
            outputs = model(vol_t)
            probs   = torch.softmax(outputs, dim=1).mean(dim=0)
            val_probs.append(probs[1].item())
            val_targets_list.append(y_t.item())

    best_thresh = 0.50
    best_score  = -1.0
    for th in np.linspace(0.30, 0.75, 46):
        th_preds = [1 if p >= th else 0 for p in val_probs]
        rec  = recall_score(val_targets_list, th_preds, zero_division=0)
        spec = calculate_specificity(val_targets_list, th_preds)
        bal  = balanced_accuracy_score(val_targets_list, th_preds)
        # Jointly optimise Accuracy (Balanced), PD Recall, and prevent degenerate collapse
        score = bal + 0.15 * rec + 0.20 * min(rec, spec)
        if score > best_score:
            best_score  = score
            best_thresh = th

    print(f"Optimal Decision Threshold: {best_thresh:.3f}  (score={best_score:.3f})")

    # ── Final Test Evaluation ─────────────────────────────────────────────────
    test_probs, test_targets_list = [], []
    with torch.no_grad():
        for i in range(len(test_ds)):
            vol_t, y_t = test_ds.get_volume_triplets(i)
            vol_t = vol_t.to(device)
            outputs = model(vol_t)
            probs   = torch.softmax(outputs, dim=1).mean(dim=0)
            test_probs.append(probs[1].item())
            test_targets_list.append(y_t.item())

    test_preds = [1 if p >= best_thresh else 0 for p in test_probs]

    acc      = accuracy_score(test_targets_list, test_preds)
    prec     = precision_score(test_targets_list, test_preds, zero_division=0)
    rec      = recall_score(test_targets_list, test_preds, zero_division=0)
    spec     = calculate_specificity(test_targets_list, test_preds)
    f1       = f1_score(test_targets_list, test_preds, zero_division=0)
    bal_acc  = balanced_accuracy_score(test_targets_list, test_preds)
    auc      = roc_auc_score(test_targets_list, test_probs)
    cm       = confusion_matrix(test_targets_list, test_preds, labels=[0, 1])

    print("\n" + "=" * 68)
    print("         NEUROLENS AI — FINAL TEST EVALUATION METRICS")
    print("=" * 68)
    print(f"  Accuracy:             {acc     * 100:.2f}%  ({int(acc*len(test_targets_list))}/{len(test_targets_list)} subjects correct)")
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

    # Save metrics CSV
    metrics_df = pd.DataFrame([{
        "Accuracy": acc, "Precision": prec, "Recall_Sensitivity": rec,
        "Specificity": spec, "Balanced_Accuracy": bal_acc,
        "F1_Score": f1, "ROC_AUC": auc, "Threshold": best_thresh
    }])
    metrics_df.to_csv(metrics_csv_path, index=False)
    if HAS_ALT_DIR and metrics_csv_path.resolve() != ALT_METRICS.resolve():
        metrics_df.to_csv(ALT_METRICS, index=False)
    print(f"Metrics saved to {metrics_csv_path}")

    # Save plots
    plot_training_curves(history, plots_dir=plots_dir)
    plot_confusion_matrix_heatmap(cm, plots_dir=plots_dir)

    return metrics_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroLens AI ResNet18 on 2.5D MRI slices.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to nifti_processed directory")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory for cached .npy slice bags")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save model, metrics, and plots")
    parser.add_argument("--arch", type=str, default="resnet18", choices=["resnet18", "densenet121"])
    parser.add_argument("--epochs", type=int, default=28)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop", type=int, default=8)
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--rebuild-splits", action="store_true")
    args = parser.parse_args()

    train_and_evaluate(
        epochs         = args.epochs,
        batch_size     = args.batch_size,
        seed           = args.seed,
        early_stop     = args.early_stop,
        warmup_epochs  = args.warmup_epochs,
        data_dir       = args.data_dir,
        cache_dir      = args.cache_dir,
        output_dir     = args.output_dir,
        num_workers    = args.num_workers,
        rebuild_splits = args.rebuild_splits,
        arch           = args.arch,
        mixup_alpha    = args.mixup_alpha,
    )
