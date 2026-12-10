import os
import sys
import shutil
import argparse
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
from torch.utils.data import DataLoader
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, confusion_matrix, balanced_accuracy_score, roc_auc_score
)

from src.dataset import MRISliceDataset, find_manifest_csv, find_nifti_processed_dir
from src.model import build_model

BASE_DIR = Path(__file__).resolve().parent.parent


def calculate_specificity(y_true, y_pred):
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return tn / (tn + fp + 1e-8)


def freeze_batchnorm(model):
    for m in model.modules():
        if isinstance(m, (nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d)):
            m.eval()


def get_head_and_unfreeze_keys(arch):
    mapping = {
        "swin_t":          ("head",       ["features.5", "features.6", "features.7", "norm", "head"]),
        "convnext_tiny":   ("classifier", ["features.6", "features.7", "classifier"]),
        "efficientnet_b0": ("classifier", ["features.6", "features.7", "features.8", "classifier"]),
        "vit_b_16":        ("heads",      ["encoder.layers.encoder_layer_10", "encoder.layers.encoder_layer_11", "encoder.ln", "heads"]),
        "densenet121":     ("classifier", ["denseblock4", "norm5", "classifier"]),
        "resnet18":        ("fc",         ["layer3", "layer4", "fc"]),
    }
    return mapping[arch]


def configure_trainable_layers(model, arch, phase=1):
    head_key, unfreeze_keys = get_head_and_unfreeze_keys(arch)
    for name, param in model.backbone.named_parameters():
        if phase == 1:
            param.requires_grad = (head_key in name)
        else:
            param.requires_grad = any(name.startswith(k) or (k in name) for k in unfreeze_keys)
    freeze_batchnorm(model)


def make_optimizer(model, arch, backbone_lr, head_lr):
    head_key, _ = get_head_and_unfreeze_keys(arch)
    backbone_params = [p for n, p in model.backbone.named_parameters() if p.requires_grad and head_key not in n]
    head_params     = [p for n, p in model.backbone.named_parameters() if p.requires_grad and head_key in n]
    return optim.AdamW([
        {"params": backbone_params, "lr": backbone_lr, "weight_decay": 5e-2},
        {"params": head_params,     "lr": head_lr,     "weight_decay": 5e-2},
    ])


def load_clean_cohort(data_dir, min_depth=80):
    manifest = pd.read_csv(find_manifest_csv())
    label_map = {}
    for _, row in manifest.iterrows():
        sub = str(row["subject_id"]).strip()
        diag = str(row["diagnosis"])
        label_map[sub] = 1 if "Parkinson" in diag else 0

    reader = sitk.ImageFileReader()
    subjects, labels = [], []
    for p in sorted(Path(data_dir).glob("*_prep.nii.gz")):
        sub = p.name.replace("_prep.nii.gz", "")
        if sub not in label_map:
            continue
        try:
            reader.SetFileName(str(p))
            reader.ReadImageInformation()
            if min(reader.GetSize()) >= min_depth:
                subjects.append(sub)
                labels.append(label_map[sub])
        except Exception:
            continue
    return np.array(subjects), np.array(labels, dtype=np.int64)


def eval_dataset_probs(model, ds, device, criterion=None, use_tta=True):
    model.eval()
    probs_list, targets_list = [], []
    loss_sum = 0.0
    with torch.no_grad():
        for i in range(len(ds)):
            vol_t, y_t = ds.get_volume_triplets(i)
            vol_t = vol_t.to(device)
            outputs = model(vol_t)
            if use_tta:
                outputs = 0.5 * (outputs + model(torch.flip(vol_t, dims=[-1])))
            if criterion is not None:
                mean_logits = outputs.mean(dim=0, keepdim=True)
                loss_sum += criterion(mean_logits, y_t.unsqueeze(0).to(device)).item()
            probs = torch.softmax(outputs, dim=1).mean(dim=0)
            probs_list.append(probs[1].item())
            targets_list.append(y_t.item())
    return np.array(probs_list), np.array(targets_list), loss_sum / max(1, len(ds))


def plot_curves(history, out_path):
    epochs = range(1, len(history["train_loss"]) + 1)
    fig, axes = plt.subplots(1, 2, figsize=(13, 5))
    fig.patch.set_facecolor("#07090e")
    for ax in axes:
        ax.set_facecolor("#07090e")
        ax.tick_params(colors="#94a3b8")
        ax.grid(True, color="#1e293b", ls=":")

    axes[0].plot(epochs, history["train_loss"], color="#3b82f6", lw=2, label="Train Loss")
    axes[0].plot(epochs, history["val_loss"],   color="#8b5cf6", lw=2, ls="--", label="Val Loss")
    axes[0].set_title("Fold 1 Training vs Validation Loss", color="#f8fafc", fontweight="bold")
    axes[0].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    axes[1].plot(epochs, history["train_bal"], color="#10b981", lw=2, label="Train Bal Acc (%)")
    axes[1].plot(epochs, history["val_bal"],   color="#06b6d4", lw=2, ls="--", label="Val Bal Acc (%)")
    axes[1].set_title("Fold 1 Balanced Accuracy", color="#f8fafc", fontweight="bold")
    axes[1].legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")

    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def plot_cm(cm, arch, out_path):
    fig, ax = plt.subplots(figsize=(6, 5))
    fig.patch.set_facecolor("#07090e")
    ax.set_facecolor("#07090e")
    im = ax.imshow(cm, cmap="Blues")
    fig.colorbar(im)
    labels = ["Healthy Control", "Parkinson's"]
    ax.set_xticks([0, 1]); ax.set_yticks([0, 1])
    ax.set_xticklabels(labels, color="#f8fafc", fontweight="bold")
    ax.set_yticklabels(labels, color="#f8fafc", fontweight="bold")
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center",
                    color="white" if cm[i, j] > cm.max() / 2 else "#cbd5e1", fontsize=15, fontweight="bold")
    ax.set_title(f"{arch} Out-of-Fold Confusion Matrix", color="#f8fafc", fontweight="bold")
    plt.tight_layout()
    fig.savefig(out_path, dpi=200, bbox_inches="tight")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=str(BASE_DIR / "data"))
    parser.add_argument("--arch", type=str, default="swin_t")
    parser.add_argument("--view-mode", type=str, default="ortho", choices=["ortho", "axial"])
    parser.add_argument("--min-depth", type=int, default=80)
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--warmup-epochs", type=int, default=4)
    parser.add_argument("--early-stop", type=int, default=8)
    parser.add_argument("--mixup-alpha", type=float, default=0.2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    data_dir = Path(args.data_dir) if args.data_dir else find_nifti_processed_dir()
    out_root = Path(args.output_dir)
    out_root.mkdir(parents=True, exist_ok=True)
    cache_root = Path("/content") if Path("/content").exists() else out_root
    cache_dir = cache_root / f"{args.view_mode}_cache_d{args.min_depth}"

    subjects, labels = load_clean_cohort(data_dir, min_depth=args.min_depth)
    labels_dict = dict(zip(subjects.tolist(), labels.tolist()))

    print(f"Using device: {device} | Arch: {args.arch} | View: {args.view_mode} | min_depth={args.min_depth} | CV folds={args.cv_folds}")
    print(f"Config: {args.epochs} epochs | batch={args.batch_size} | warmup={args.warmup_epochs} | early_stop={args.early_stop}")
    print(f"Loaded {len(subjects)} clean subjects (PD={int(labels.sum())}, HC={int(len(labels) - labels.sum())})")

    skf = StratifiedKFold(n_splits=args.cv_folds, shuffle=True, random_state=args.seed)
    oof_probs = np.zeros(len(subjects), dtype=np.float64)
    best_overall_auc = -1.0
    best_overall_ckpt = None
    first_fold_history = None

    for fold_idx, (train_idx, val_idx) in enumerate(skf.split(subjects, labels), 1):
        train_ids = subjects[train_idx].tolist()
        val_ids   = subjects[val_idx].tolist()

        train_ds = MRISliceDataset(train_ids, labels_dict, data_dir=data_dir, cache_dir=cache_dir, is_train=True, bag_mode=True, view_mode=args.view_mode)
        val_ds   = MRISliceDataset(val_ids,   labels_dict, data_dir=data_dir, cache_dir=cache_dir, is_train=False, bag_mode=True, view_mode=args.view_mode)
        train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=torch.cuda.is_available())

        counts = np.bincount(labels[train_idx])
        weights = torch.tensor([1.0 / counts[0], 1.0 / counts[1]], dtype=torch.float32, device=device)
        weights = weights / weights.sum()
        criterion = nn.CrossEntropyLoss(weight=weights)

        model = build_model(num_classes=2, pretrained=True, device=device, arch=args.arch, dropout_rate=0.5)
        configure_trainable_layers(model, arch=args.arch, phase=1)
        optimizer = make_optimizer(model, arch=args.arch, backbone_lr=0.0, head_lr=1e-3)
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.warmup_epochs), eta_min=1e-5)

        fold_ckpt = out_root / f"{args.arch}_fold{fold_idx}.pth"
        best_val_auc = -1.0
        no_improve = 0
        unfreeze_done = False
        history = {"train_loss": [], "val_loss": [], "train_bal": [], "val_bal": []}

        print(f"\n[Fold {fold_idx}/{args.cv_folds}] Train={len(train_ids)} | Val={len(val_ids)} | Phase 1 warmup={args.warmup_epochs}ep")

        for epoch in range(1, args.epochs + 1):
            if epoch == args.warmup_epochs + 1 and not unfreeze_done:
                b_lr = 2e-5 if args.arch in ("swin_t", "convnext_tiny", "vit_b_16") else 1e-5
                h_lr = 1e-4
                print(f"  >>> Epoch {epoch}: Phase 2 — Fine-tuning (lr={b_lr})")
                configure_trainable_layers(model, arch=args.arch, phase=2)
                optimizer = make_optimizer(model, arch=args.arch, backbone_lr=b_lr, head_lr=h_lr)
                scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(1, args.epochs - args.warmup_epochs), eta_min=1e-7)
                unfreeze_done = True
                best_val_auc = -1.0
                no_improve = 0

            model.train()
            if unfreeze_done:
                freeze_batchnorm(model)
            tr_loss = 0.0
            tr_preds, tr_targs = [], []

            for x_bag, y_b in train_loader:
                x_bag, y_b = x_bag.to(device), y_b.to(device)
                bsz, k_slices = x_bag.shape[0], x_bag.shape[1]

                if args.mixup_alpha > 0.0 and bsz > 1:
                    lam = float(np.random.beta(args.mixup_alpha, args.mixup_alpha))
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

                tr_loss += loss.item() * bsz
                tr_preds.extend(torch.argmax(bag_logits, dim=1).cpu().numpy())
                tr_targs.extend(y_b.cpu().numpy())

            scheduler.step()
            tr_loss /= max(1, len(train_ids))
            tr_bal = balanced_accuracy_score(tr_targs, tr_preds) * 100.0

            val_probs, val_targs, val_loss = eval_dataset_probs(model, val_ds, device, criterion=criterion, use_tta=True)
            val_preds = (val_probs >= 0.5).astype(int)
            val_bal = balanced_accuracy_score(val_targs, val_preds) * 100.0
            val_auc = roc_auc_score(val_targs, val_probs)
            val_rec = recall_score(val_targs, val_preds, zero_division=0)
            val_spec = calculate_specificity(val_targs, val_preds)

            history["train_loss"].append(tr_loss)
            history["val_loss"].append(val_loss)
            history["train_bal"].append(tr_bal)
            history["val_bal"].append(val_bal)

            tag = "FT" if unfreeze_done else "WU"
            print(f"  [{tag}] Ep {epoch:02d}/{args.epochs:02d} | TrLoss {tr_loss:.3f} Bal {tr_bal:.1f}% | ValLoss {val_loss:.3f} Bal {val_bal:.1f}% | AUC {val_auc:.3f} Rec {val_rec:.2f} Spec {val_spec:.2f}")

            if val_auc > best_val_auc:
                best_val_auc = val_auc
                torch.save(model.state_dict(), fold_ckpt)
                no_improve = 0
            else:
                no_improve += 1
                if unfreeze_done and no_improve >= args.early_stop:
                    print(f"  >>> Early stopping at epoch {epoch}")
                    break

        print(f"  --> Fold {fold_idx} Best Val AUC: {best_val_auc:.4f}")
        model.load_state_dict(torch.load(fold_ckpt, map_location=device))
        fold_oof, _, _ = eval_dataset_probs(model, val_ds, device, use_tta=True)
        oof_probs[val_idx] = fold_oof

        if best_val_auc > best_overall_auc:
            best_overall_auc = best_val_auc
            best_overall_ckpt = fold_ckpt
        if fold_idx == 1:
            first_fold_history = history

    best_thresh, best_score = 0.50, -1.0
    for th in np.linspace(0.25, 0.65, 41):
        preds = (oof_probs >= th).astype(int)
        rec = recall_score(labels, preds, zero_division=0)
        prec = precision_score(labels, preds, zero_division=0)
        bal = balanced_accuracy_score(labels, preds)
        score = (2.0 * rec) + (0.8 * prec) + (1.2 * bal)
        if score >= best_score:
            best_score, best_thresh = score, float(th)

    oof_preds = (oof_probs >= best_thresh).astype(int)
    acc = accuracy_score(labels, oof_preds)
    prec = precision_score(labels, oof_preds, zero_division=0)
    rec = recall_score(labels, oof_preds, zero_division=0)
    spec = calculate_specificity(labels, oof_preds)
    bal_acc = balanced_accuracy_score(labels, oof_preds)
    f1 = f1_score(labels, oof_preds, zero_division=0)
    auc = roc_auc_score(labels, oof_probs)
    cm = confusion_matrix(labels, oof_preds, labels=[0, 1])

    print(f"\nOptimal Decision Threshold: {best_thresh:.3f}  (score={best_score:.3f})")
    print("\n" + "=" * 68)
    print(f"  NEUROLENS AI — 5-FOLD OUT-OF-FOLD EVALUATION ({len(subjects)} SUBJECTS)")
    print("=" * 68)
    print(f"  Accuracy:             {acc * 100:.2f}%  ({int((oof_preds == labels).sum())}/{len(subjects)} subjects correct)")
    print(f"  Precision:            {prec * 100:.2f}%")
    print(f"  Recall (Sensitivity): {rec * 100:.2f}%")
    print(f"  Specificity:          {spec * 100:.2f}%")
    print(f"  Balanced Accuracy:    {bal_acc * 100:.2f}%")
    print(f"  F1 Score:             {f1:.4f}")
    print(f"  ROC-AUC:              {auc:.4f}")
    print(f"  Decision Threshold:   {best_thresh:.3f}")
    print("\nConfusion Matrix:")
    print(f"  TN={cm[0,0]}  FP={cm[0,1]}")
    print(f"  FN={cm[1,0]}  TP={cm[1,1]}")
    print("=" * 68)

    best_model_out = out_root / f"best_{args.arch}.pth"
    if best_overall_ckpt and best_overall_ckpt.exists():
        shutil.copy(best_overall_ckpt, best_model_out)

    metrics_csv = out_root / "midsem_test_metrics.csv"
    pd.DataFrame([{
        "Architecture": args.arch, "Subjects": len(subjects),
        "Accuracy": acc, "Precision": prec, "Recall_Sensitivity": rec,
        "Specificity": spec, "Balanced_Accuracy": bal_acc,
        "F1_Score": f1, "ROC_AUC": auc, "Threshold": best_thresh
    }]).to_csv(metrics_csv, index=False)

    if first_fold_history:
        plot_curves(first_fold_history, out_root / "training_curves.png")
    plot_cm(cm, args.arch, out_root / "confusion_matrix.png")
    print(f"Metrics saved to {metrics_csv} | Best model: {best_model_out}")


if __name__ == "__main__":
    main()
