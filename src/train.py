import os
import sys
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
import torch.optim as optim
from torch.utils.data import DataLoader, WeightedRandomSampler
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, balanced_accuracy_score, roc_auc_score
)

from src.dataset import (
    MRISliceDataset, create_patient_level_splits,
    find_manifest_csv, find_nifti_processed_dir
)
from src.model import build_model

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


def get_amp_tools(device):
    """Return (autocast_ctx_factory, GradScaler) compatible across PyTorch 2.x."""
    if device.type != "cuda":
        return nullcontext, None
    if hasattr(torch, "amp") and hasattr(torch.amp, "autocast"):
        return (lambda: torch.amp.autocast("cuda")), torch.amp.GradScaler("cuda")
    return torch.cuda.amp.autocast, torch.cuda.amp.GradScaler()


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


def plot_training_curves(history, plots_dir=PLOTS_DIR):
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#07090e")
    for ax in axes:
        ax.set_facecolor("#07090e")

    axes[0].plot(epochs, history["train_loss"], color="#3b82f6", lw=2.5, marker="o", label="Train Loss")
    axes[0].plot(epochs, history["val_loss"], color="#8b5cf6", lw=2.5, marker="s", ls="--", label="Val Loss")
    axes[0].set_title("① Training vs Validation Loss (ConvNeXt-Tiny)", color="#f8fafc", fontsize=12, fontweight="bold")
    axes[0].set_xlabel("Epoch", color="#94a3b8")
    axes[0].set_ylabel("Cross-Entropy Loss", color="#94a3b8")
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


def plot_confusion_matrix_heatmap(cm, plots_dir=PLOTS_DIR):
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

    ax.set_title("④ ConvNeXt-Tiny Confusion Matrix", color="#f8fafc", fontsize=12, fontweight="bold", pad=10)
    ax.set_xlabel("Predicted Label", color="#94a3b8")
    ax.set_ylabel("True Clinical Label", color="#94a3b8")

    plt.tight_layout()
    save_plot(fig, "plot4_confusion_matrix.png", plots_dir=plots_dir)
    save_plot(fig, "confusion_matrix.png", plots_dir=plots_dir)
    plt.close(fig)
    print("Saved confusion matrix plot.")


def make_optimizer(model, backbone_lr, head_lr, weight_decay=5e-2):
    """
    Differential AdamW learning rates for ConvNeXt-Tiny, excluding biases and
    LayerNorm / 1D parameters from weight decay.
    """
    backbone_decay, backbone_no_decay = [], []
    head_decay, head_no_decay = [], []

    for name, param in model.backbone.named_parameters():
        if not param.requires_grad:
            continue
        is_no_decay = param.ndim < 2 or name.endswith(".bias") or "layer_scale" in name
        is_head = name.startswith("classifier")
        if is_head:
            (head_no_decay if is_no_decay else head_decay).append(param)
        else:
            (backbone_no_decay if is_no_decay else backbone_decay).append(param)

    param_groups = []
    if backbone_decay:
        param_groups.append({"params": backbone_decay, "lr": backbone_lr, "weight_decay": weight_decay})
    if backbone_no_decay:
        param_groups.append({"params": backbone_no_decay, "lr": backbone_lr, "weight_decay": 0.0})
    if head_decay:
        param_groups.append({"params": head_decay, "lr": head_lr, "weight_decay": weight_decay})
    if head_no_decay:
        param_groups.append({"params": head_no_decay, "lr": head_lr, "weight_decay": 0.0})

    return optim.AdamW(param_groups)


def configure_trainable_layers(model, phase, unfreeze_stage3=False):
    """
    ConvNeXt-Tiny uses LayerNorm (no BatchNorm stats drift).
    Phase 1: train classifier head (LayerNorm2d + Linear) only.
    Phase 2: unfreeze Stage 4 (features.6 + features.7) + classifier (and optionally Stage 3).
    """
    if phase == 1:
        for name, param in model.backbone.named_parameters():
            param.requires_grad = name.startswith("classifier")
    else:
        unfreeze_prefixes = ["features.6", "features.7", "classifier"]
        if unfreeze_stage3:
            unfreeze_prefixes.extend(["features.4", "features.5"])
        for name, param in model.backbone.named_parameters():
            param.requires_grad = any(name.startswith(p) for p in unfreeze_prefixes)


def eval_dataset_probs(model, ds, device, criterion=None, use_tta=True):
    """Evaluate a dataset at the patient/volume level (with optional horizontal-flip TTA)."""
    model.eval()
    probs_list, targets_list = [], []
    loss_sum = 0.0
    autocast_ctx, _ = get_amp_tools(device)

    with torch.no_grad():
        for i in range(len(ds)):
            vol_t, y_t = ds.get_volume_triplets(i)
            vol_t = vol_t.to(device)
            with autocast_ctx():
                outputs = model(vol_t)
                if use_tta:
                    outputs_flip = model(torch.flip(vol_t, dims=[-1]))
                    outputs = 0.5 * (outputs + outputs_flip)
                if criterion is not None:
                    mean_logits = outputs.mean(dim=0, keepdim=True)
                    loss_sum += criterion(mean_logits, y_t.unsqueeze(0).to(device)).item()
            probs = torch.softmax(outputs.float(), dim=1).mean(dim=0)
            probs_list.append(probs[1].item())
            targets_list.append(y_t.item())

    avg_loss = loss_sum / max(1, len(ds))
    return np.array(probs_list), np.array(targets_list), avg_loss


def calibrate_threshold(probs, targets):
    """Pick threshold maximising Balanced Accuracy + PD Recall without degenerate collapse."""
    best_thresh, best_score = 0.50, -1.0
    for th in np.linspace(0.30, 0.75, 46):
        preds = (probs >= th).astype(int)
        rec = recall_score(targets, preds, zero_division=0)
        spec = calculate_specificity(targets, preds)
        bal = balanced_accuracy_score(targets, preds)
        score = bal + 0.15 * rec + 0.20 * min(rec, spec)
        if score > best_score:
            best_score = score
            best_thresh = float(th)
    return best_thresh, float(best_score)


def train_single_fold(
    train_ids, val_ids, labels_dict, data_dir, cache_dir,
    device, epochs, batch_size, warmup_epochs, early_stop,
    num_workers, mixup_alpha, view_mode, ckpt_path,
    fold_label="Fold 1", unfreeze_stage3=False, drop_path_rate=0.2,
):
    train_ds = MRISliceDataset(train_ids, labels_dict, data_dir=data_dir, cache_dir=cache_dir, is_train=True, bag_mode=True, view_mode=view_mode)
    val_ds   = MRISliceDataset(val_ids,   labels_dict, data_dir=data_dir, cache_dir=cache_dir, is_train=False, bag_mode=True, view_mode=view_mode)

    sample_labels = [train_ds.get_sample_label(i) for i in range(len(train_ds))]
    class_counts  = np.bincount(sample_labels)
    sample_weights = torch.DoubleTensor([1.0 / class_counts[lbl] for lbl in sample_labels])
    sampler = WeightedRandomSampler(weights=sample_weights, num_samples=len(sample_weights), replacement=True)
    train_loader = DataLoader(train_ds, batch_size=batch_size, sampler=sampler, num_workers=num_workers, pin_memory=(device.type == "cuda"))

    model = build_model(
        num_classes=2,
        pretrained=True,
        device=device,
        arch="convnext_tiny",
        dropout_rate=0.5,
        drop_path_rate=drop_path_rate,
    )
    configure_trainable_layers(model, phase=1)

    loss_weights = torch.tensor([1.0, 1.15], dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=loss_weights, label_smoothing=0.05)

    optimizer = make_optimizer(model, backbone_lr=0.0, head_lr=5e-4)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs), eta_min=1e-6)
    autocast_ctx, scaler = get_amp_tools(device)

    history = {"train_loss": [], "train_bal_acc": [], "val_loss": [], "val_bal_acc": [], "unfreeze_epoch": None}
    best_val_metric = -1.0
    best_val_auc = 0.0
    no_improve_count = 0
    unfreeze_done = False

    print(f"\n[{fold_label}] ConvNeXt-Tiny | Train={len(train_ds)} | Val={len(val_ds)} | Phase 1 warmup={warmup_epochs}ep")
    for epoch in range(1, epochs + 1):
        if epoch == warmup_epochs + 1 and not unfreeze_done:
            stage_desc = "Stages 3-4" if unfreeze_stage3 else "Stage 4"
            print(f"  >>> Epoch {epoch}: Phase 2 — Fine-tuning ConvNeXt-Tiny {stage_desc} + Head (backbone_lr=2e-5, head_lr=1e-4)")
            configure_trainable_layers(model, phase=2, unfreeze_stage3=unfreeze_stage3)
            optimizer = make_optimizer(model, backbone_lr=2e-5, head_lr=1e-4)
            scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, epochs - warmup_epochs), eta_min=1e-7)
            unfreeze_done = True
            history["unfreeze_epoch"] = epoch
            no_improve_count = 0

        model.train()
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
            with autocast_ctx():
                flat_out = model(x_mixed.view(bsz * k_slices, 3, 224, 224))
                bag_logits = flat_out.view(bsz, k_slices, 2).mean(dim=1)
                loss = lam * criterion(bag_logits, y_a) + (1.0 - lam) * criterion(bag_logits, y_b_perm)

            if scaler is not None:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
                optimizer.step()

            running_loss += loss.item() * bsz
            all_preds.extend(torch.argmax(bag_logits.detach(), dim=1).cpu().numpy())
            all_targets.extend(y_b.cpu().numpy())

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
            f"  [{phase_tag}] Ep {epoch:02d}/{epochs:02d} | "
            f"TrLoss {epoch_train_loss:.3f} Bal {epoch_train_bal_acc:4.1f}% | "
            f"ValLoss {epoch_val_loss:.3f} Bal {epoch_val_bal_acc:4.1f}% | "
            f"AUC {val_auc:.3f} Rec {val_rec:.2f} Spec {val_spec:.2f}"
        )

        val_metric = (val_auc * 100.0) + (0.5 * epoch_val_bal_acc)
        if val_metric >= best_val_metric:
            best_val_metric = val_metric
            best_val_auc = val_auc
            torch.save(model.state_dict(), ckpt_path)
            no_improve_count = 0
        else:
            no_improve_count += 1
            if no_improve_count >= early_stop and unfreeze_done:
                print(f"  >>> Early stopping at epoch {epoch}")
                break

    model.load_state_dict(torch.load(ckpt_path, map_location=device))
    oof_probs, oof_targets, _ = eval_dataset_probs(model, val_ds, device, use_tta=True)
    return oof_probs, oof_targets, best_val_auc, history


def train_and_evaluate(
    epochs          = 22,
    batch_size      = 8,
    seed            = 42,
    early_stop      = 6,
    warmup_epochs   = 8,
    data_dir        = None,
    cache_dir       = None,
    output_dir      = None,
    num_workers     = 2,
    rebuild_splits  = False,
    arch            = "convnext_tiny",
    mixup_alpha     = 0.0,
    min_depth       = 80,
    view_mode       = "ortho",
    cv_folds        = 5,
    unfreeze_stage3 = False,
    drop_path_rate  = 0.2,
):
    if arch != "convnext_tiny":
        raise ValueError(f"Unsupported architecture '{arch}'. Only 'convnext_tiny' is enabled.")

    torch.manual_seed(seed)
    np.random.seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"\nUsing device: {device} | Arch: convnext_tiny | View: {view_mode} | min_depth={min_depth} | CV folds={cv_folds}")
    print(f"Config: {epochs} epochs | batch={batch_size} | warmup={warmup_epochs} | early_stop={early_stop} | mixup={mixup_alpha} | drop_path={drop_path_rate}")

    out_root = Path(output_dir) if output_dir else (BASE_DIR / "data")
    plots_dir = out_root / "plots"
    best_model_path = out_root / "best_convnext_tiny.pth"
    metrics_csv_path = out_root / "midsem_test_metrics.csv"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)

    resolved_data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
    cache_name = f"{view_mode}_cache_d{min_depth}"
    default_cache = Path(f"/content/{cache_name}") if Path("/content").exists() else (resolved_data_dir.parent / cache_name)
    resolved_cache_dir = Path(cache_dir) if cache_dir else default_cache

    if cv_folds > 1:
        manifest = pd.read_csv(find_manifest_csv())
        diag_map = {str(r["subject_id"]): (1 if "Parkinson" in str(r["diagnosis"]) else 0) for _, r in manifest.iterrows()}
        reader = sitk.ImageFileReader()
        valid_ids, valid_labels = [], []
        for p in sorted(resolved_data_dir.glob("*_prep.nii.gz")):
            sub = p.name.replace("_prep.nii.gz", "")
            if sub not in diag_map:
                continue
            try:
                reader.SetFileName(str(p))
                reader.ReadImageInformation()
                if min(reader.GetSize()) >= min_depth:
                    valid_ids.append(sub)
                    valid_labels.append(diag_map[sub])
            except Exception:
                continue

        if len(valid_ids) < 20:
            raise FileNotFoundError(f"Only {len(valid_ids)} subjects with min_depth>={min_depth} found in '{resolved_data_dir}'.")

        labels_dict = dict(zip(valid_ids, valid_labels))
        print(f"Loaded {len(valid_ids)} clean subjects (PD={sum(valid_labels)}, HC={len(valid_labels)-sum(valid_labels)})")
        _ = MRISliceDataset(valid_ids, labels_dict, data_dir=resolved_data_dir, cache_dir=resolved_cache_dir, is_train=False, view_mode=view_mode)

        skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
        all_oof_probs, all_oof_targets = [], []
        best_fold_auc = -1.0
        best_history = None

        for fold_idx, (tr_idx, va_idx) in enumerate(skf.split(valid_ids, valid_labels), 1):
            tr_ids = [valid_ids[i] for i in tr_idx]
            va_ids = [valid_ids[i] for i in va_idx]
            fold_ckpt = out_root / f"_tmp_fold{fold_idx}_convnext_tiny.pth"
            f_probs, f_targets, f_auc, f_hist = train_single_fold(
                tr_ids, va_ids, labels_dict, resolved_data_dir, resolved_cache_dir,
                device, epochs, batch_size, warmup_epochs, early_stop,
                num_workers, mixup_alpha, view_mode, fold_ckpt,
                fold_label=f"Fold {fold_idx}/{cv_folds}",
                unfreeze_stage3=unfreeze_stage3, drop_path_rate=drop_path_rate,
            )
            all_oof_probs.append(f_probs)
            all_oof_targets.append(f_targets)
            print(f"  --> Fold {fold_idx} Best Val AUC: {f_auc:.4f}")
            if f_auc >= best_fold_auc:
                best_fold_auc = f_auc
                best_history = f_hist
                torch.save(torch.load(fold_ckpt, map_location="cpu"), best_model_path)
                if HAS_ALT_DIR and best_model_path.resolve() != ALT_MODEL.resolve():
                    torch.save(torch.load(fold_ckpt, map_location="cpu"), ALT_MODEL)
            if fold_ckpt.exists():
                fold_ckpt.unlink()

        eval_probs = np.concatenate(all_oof_probs)
        eval_targets = np.concatenate(all_oof_targets)
        best_thresh, best_score = calibrate_threshold(eval_probs, eval_targets)
        history = best_history
        eval_title = f"NEUROLENS AI (CONVNEXT-TINY) — {cv_folds}-FOLD OOF ({len(eval_targets)} SUBJECTS)"
    else:
        splits = create_patient_level_splits(data_dir=resolved_data_dir, out_json=SPLITS_JSON, min_depth=min_depth, seed=seed)
        train_ids, val_ids, test_ids = splits["train"], splits["val"], splits["test"]
        val_probs, val_targets, _, history = train_single_fold(
            train_ids, val_ids, splits["labels"], resolved_data_dir, resolved_cache_dir,
            device, epochs, batch_size, warmup_epochs, early_stop,
            num_workers, mixup_alpha, view_mode, best_model_path,
            fold_label="Single Split",
            unfreeze_stage3=unfreeze_stage3, drop_path_rate=drop_path_rate,
        )
        best_thresh, best_score = calibrate_threshold(val_probs, val_targets)
        model = build_model(num_classes=2, pretrained=False, device=device, arch="convnext_tiny", dropout_rate=0.5, drop_path_rate=drop_path_rate)
        model.load_state_dict(torch.load(best_model_path, map_location=device))
        test_ds = MRISliceDataset(test_ids, splits["labels"], data_dir=resolved_data_dir, cache_dir=resolved_cache_dir, is_train=False, bag_mode=True, view_mode=view_mode)
        eval_probs, eval_targets, _ = eval_dataset_probs(model, test_ds, device, use_tta=True)
        eval_title = f"NEUROLENS AI (CONVNEXT-TINY) — TEST EVALUATION ({len(eval_targets)} SUBJECTS)"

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
        "Architecture": "convnext_tiny",
        "Accuracy": acc, "Precision": prec, "Recall_Sensitivity": rec,
        "Specificity": spec, "Balanced_Accuracy": bal_acc,
        "F1_Score": f1, "ROC_AUC": auc, "Threshold": best_thresh
    }])
    metrics_df.to_csv(metrics_csv_path, index=False)
    if HAS_ALT_DIR and metrics_csv_path.resolve() != ALT_METRICS.resolve():
        metrics_df.to_csv(ALT_METRICS, index=False)
    print(f"Metrics saved to {metrics_csv_path} | Best model: {best_model_path}")

    plot_training_curves(history, plots_dir=plots_dir)
    plot_confusion_matrix_heatmap(cm, plots_dir=plots_dir)
    return metrics_df


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train NeuroLens AI ConvNeXt-Tiny on 2.5D MRI bags.")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to nifti_processed directory")
    parser.add_argument("--cache-dir", type=str, default=None, help="Directory for cached .npy slice bags")
    parser.add_argument("--output-dir", type=str, default=None, help="Directory to save model, metrics, and plots")
    parser.add_argument("--arch", type=str, default="convnext_tiny", choices=["convnext_tiny"])
    parser.add_argument("--epochs", type=int, default=22)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--early-stop", type=int, default=6)
    parser.add_argument("--warmup-epochs", type=int, default=8)
    parser.add_argument("--mixup-alpha", type=float, default=0.0)
    parser.add_argument("--min-depth", type=int, default=80)
    parser.add_argument("--view-mode", type=str, default="ortho", choices=["ortho", "axial"])
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--unfreeze-stage3", action="store_true", help="Also unfreeze ConvNeXt Stage 3 during fine-tuning")
    parser.add_argument("--drop-path-rate", type=float, default=0.2, help="Stochastic depth drop path rate")
    parser.add_argument("--rebuild-splits", action="store_true")
    args = parser.parse_args()

    train_and_evaluate(
        epochs          = args.epochs,
        batch_size      = args.batch_size,
        seed            = args.seed,
        early_stop      = args.early_stop,
        warmup_epochs   = args.warmup_epochs,
        data_dir        = args.data_dir,
        cache_dir       = args.cache_dir,
        output_dir      = args.output_dir,
        num_workers     = args.num_workers,
        rebuild_splits  = args.rebuild_splits,
        arch            = args.arch,
        mixup_alpha     = args.mixup_alpha,
        min_depth       = args.min_depth,
        view_mode       = args.view_mode,
        cv_folds        = args.cv_folds,
        unfreeze_stage3 = args.unfreeze_stage3,
        drop_path_rate  = args.drop_path_rate,
    )
