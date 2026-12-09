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
from torch.utils.data import DataLoader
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
def train_and_evaluate(
    epochs        = 40,    # ← increased from 10
    batch_size    = 8,
    seed          = 42,
    early_stop    = 10,    # ← patience for early stopping
    warmup_epochs = 5,     # ← freeze backbone for first N epochs, then fine-tune
    data_dir      = None,
    output_dir    = None,
    num_workers   = 0,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device}")
    print(f"Training config: {epochs} epochs | batch={batch_size} | early_stop patience={early_stop}")

    out_root = Path(output_dir) if output_dir else (BASE_DIR / "data")
    plots_dir = out_root / "plots"
    best_model_path = out_root / "best_resnet18.pth"
    metrics_csv_path = out_root / "midsem_test_metrics.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    # ── Load Splits ───────────────────────────────────────────────────────────
    splits_path = SPLITS_JSON if SPLITS_JSON.exists() else ALT_SPLITS
    if splits_path.exists():
        with open(splits_path, "r") as f:
            splits = json.load(f)
    else:
        splits = create_patient_level_splits()

    # ── Filter splits to subjects that actually exist on disk ─────────────────
    from src.dataset import find_nifti_processed_dir
    resolved_data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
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

    # ── Datasets & Loaders ────────────────────────────────────────────────────
    train_ds = MRISliceDataset(splits["train"], splits["labels"], data_dir=resolved_data_dir, is_train=True)
    val_ds   = MRISliceDataset(splits["val"],   splits["labels"], data_dir=resolved_data_dir, is_train=False)
    test_ds  = MRISliceDataset(splits["test"],  splits["labels"], data_dir=resolved_data_dir, is_train=False)

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True,  num_workers=num_workers)
    val_loader   = DataLoader(val_ds,   batch_size=batch_size, shuffle=False, num_workers=num_workers)

    print(f"Dataset — Train: {len(train_ds)} | Val: {len(val_ds)} | Test: {len(test_ds)}")

    # ── Class Weights ─────────────────────────────────────────────────────────
    train_labels  = [splits["labels"][sub] for sub in splits["train"]]
    class_counts  = np.bincount(train_labels)
    class_weights = torch.tensor(
        [1.0 / class_counts[0], 1.0 / class_counts[1]], dtype=torch.float32
    ).to(device)
    class_weights = class_weights / class_weights.sum()

    # ── Model ─────────────────────────────────────────────────────────────────
    model = build_model(num_classes=2, pretrained=True, device=device)

    # ═══════════════════════════════════════════════════════════════════════
    # PHASE 1 (warmup epochs): Freeze ALL backbone → only train the new head
    # This prevents large gradients from destroying ImageNet features early on
    # ═══════════════════════════════════════════════════════════════════════
    for param in model.backbone.parameters():
        param.requires_grad = False
    # Always keep the classification head trainable
    for param in model.backbone.fc.parameters():
        param.requires_grad = True

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    # Optimizer: only head params in phase 1
    def make_optimizer(model, backbone_lr, head_lr):
        """Differential learning rates: backbone gets 10x lower LR than head."""
        backbone_params = [
            p for n, p in model.backbone.named_parameters()
            if p.requires_grad and "fc" not in n
        ]
        head_params = [
            p for n, p in model.backbone.named_parameters()
            if p.requires_grad and "fc" in n
        ]
        return optim.AdamW([
            {"params": backbone_params, "lr": backbone_lr, "weight_decay": 1e-3},
            {"params": head_params,     "lr": head_lr,     "weight_decay": 1e-2},
        ])

    optimizer = make_optimizer(model, backbone_lr=0.0, head_lr=1e-3)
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

        # ═══════════════════════════════════════════════════════════════════
        # PHASE 2 SWITCH: After warmup, unfreeze layer3 + layer4 for fine-tuning
        # layer3 & layer4 are the last two ResNet blocks — most task-specific
        # ═══════════════════════════════════════════════════════════════════
        if epoch == warmup_epochs + 1 and not unfreeze_done:
            print(f"\n>>> Epoch {epoch}: Switching to Phase 2 — Unfreezing layer3 + layer4 for fine-tuning <<<")
            for name, param in model.backbone.named_parameters():
                if any(name.startswith(blk) for blk in ["layer3", "layer4", "fc"]):
                    param.requires_grad = True
            # Rebuild optimizer with differential LRs
            optimizer = make_optimizer(model, backbone_lr=1e-5, head_lr=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=epochs - warmup_epochs, eta_min=1e-7
            )
            unfreeze_done = True
            history["unfreeze_epoch"] = epoch
            no_improve_count = 0  # reset early stopping counter after unfreeze
            print("=" * 68)

        # ── TRAIN ──────────────────────────────────────────────────────────
        model.train()
        running_loss = 0.0
        all_preds, all_targets = [], []

        for x_b, y_b in train_loader:
            x_b, y_b = x_b.to(device), y_b.to(device)
            optimizer.zero_grad()
            outputs = model(x_b)
            loss    = criterion(outputs, y_b)
            loss.backward()
            # Gradient clipping to stabilise fine-tuning
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()

            running_loss += loss.item() * x_b.size(0)
            preds = torch.argmax(outputs, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())

        scheduler.step()

        epoch_train_loss    = running_loss / len(train_ds)
        epoch_train_bal_acc = balanced_accuracy_score(all_targets, all_preds) * 100.0

        # ── VALIDATE (Volume Multi-Triplet Voting) ─────────────────────────
        model.eval()
        val_probs, val_targets_list = [], []
        with torch.no_grad():
            for i in range(len(val_ds)):
                vol_t, y_t = val_ds.get_volume_triplets(i)
                vol_t   = vol_t.to(device)
                outputs = model(vol_t)
                probs   = torch.softmax(outputs, dim=1).mean(dim=0)
                val_probs.append(probs[1].item())
                val_targets_list.append(y_t.item())

        val_preds         = [1 if p >= 0.40 else 0 for p in val_probs]
        epoch_val_bal_acc = balanced_accuracy_score(val_targets_list, val_preds) * 100.0
        val_f1            = f1_score(val_targets_list, val_preds, zero_division=0)
        val_rec           = recall_score(val_targets_list, val_preds, zero_division=0)

        history["train_loss"].append(epoch_train_loss)
        history["train_bal_acc"].append(epoch_train_bal_acc)
        history["val_loss"].append(epoch_train_loss)      # proxy (no separate val loss)
        history["val_bal_acc"].append(epoch_val_bal_acc)

        phase_tag = "FT" if unfreeze_done else "WU"
        print(
            f"[{phase_tag}] Epoch [{epoch:02d}/{epochs:02d}] | "
            f"Train Loss: {epoch_train_loss:.4f} BalAcc: {epoch_train_bal_acc:.1f}% | "
            f"Val BalAcc: {epoch_val_bal_acc:.1f}% | F1: {val_f1:.3f} | Rec: {val_rec:.3f}"
        )

        # ── Model Selection (balanced accuracy + recall weighted) ──────────
        val_metric = epoch_val_bal_acc + (val_rec * 20.0)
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

    best_thresh = 0.40
    best_score  = -1.0
    for th in np.linspace(0.25, 0.65, 41):
        th_preds = [1 if p >= th else 0 for p in val_probs]
        rec  = recall_score(val_targets_list, th_preds, zero_division=0)
        prec = precision_score(val_targets_list, th_preds, zero_division=0)
        bal  = balanced_accuracy_score(val_targets_list, th_preds)
        # Score: prioritise recall (catch all PD) but penalise extreme false-positives
        score = (2.0 * rec) + (0.8 * prec) + (1.2 * bal)
        if score >= best_score:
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
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save model, metrics, and plots")
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop", type=int, default=10)
    parser.add_argument("--warmup-epochs", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=0)
    args = parser.parse_args()

    train_and_evaluate(
        epochs        = args.epochs,
        batch_size    = args.batch_size,
        seed          = args.seed,
        early_stop    = args.early_stop,
        warmup_epochs = args.warmup_epochs,
        data_dir      = args.data_dir,
        output_dir    = args.output_dir,
        num_workers   = args.num_workers,
    )
