"""
Unified Multi-Architecture Ensemble Trainer for NeuroLens AI.

Trains ConvNeXt-Tiny, Swin-T, ResNet18, and ViT-B/16 on the exact same
patient-level 5-fold CV splits with Gated View-Attention & Layer-wise LR Decay,
learns optimal model importance weights out-of-fold, and saves a single
unified NeuroLensEnsemble checkpoint (`best_ensemble.pth`).
"""

import os
import sys
import shutil
import argparse
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from src.dataset import find_nifti_processed_dir, preload_slice_cache
from src.model import NeuroLensBackbone, NeuroLensEnsemble
from src.train import (
    calculate_specificity,
    calibrate_threshold,
    load_clean_subjects,
    plot_confusion_matrix_heatmap,
    resolve_training_device,
    save_plot,
    train_single_fold,
)


def compute_metrics(y_true, probs, threshold):
    preds = (probs >= threshold).astype(int)
    return {
        "Accuracy": float(accuracy_score(y_true, preds)),
        "Precision": float(precision_score(y_true, preds, zero_division=0)),
        "Recall_Sensitivity": float(recall_score(y_true, preds, zero_division=0)),
        "Specificity": float(calculate_specificity(y_true, preds)),
        "Balanced_Accuracy": float(balanced_accuracy_score(y_true, preds)),
        "F1_Score": float(f1_score(y_true, preds, zero_division=0)),
        "ROC_AUC": float(roc_auc_score(y_true, probs)),
        "Threshold": float(threshold),
    }


def optimize_simplex_weights(P, y, seed=42, n_samples=4000):
    """
    Find non-negative model importance weights (sum=1) maximising ROC-AUC + 0.5*BalAcc.
    Models that perform poorly automatically receive low/zero weightage.
    """
    m = P.shape[1]
    if m == 1:
        return np.array([1.0], dtype=np.float64)

    rng = np.random.RandomState(seed)
    # Candidate pool: individual corners, equal average, AUC-proportional, plus Dirichlet grid
    candidates = [np.eye(m)[i] for i in range(m)]
    candidates.append(np.ones(m) / m)

    indiv_aucs = np.array([max(0.0, roc_auc_score(y, P[:, i]) - 0.5) for i in range(m)])
    if indiv_aucs.sum() > 0:
        candidates.append(indiv_aucs / indiv_aucs.sum())

    dir_samples = rng.dirichlet(np.ones(m), size=n_samples)
    candidates.extend(dir_samples)

    best_w = np.ones(m) / m
    best_obj = -1e9
    for w in candidates:
        p_blend = P @ w
        auc = roc_auc_score(y, p_blend)
        bal = balanced_accuracy_score(y, (p_blend >= 0.50).astype(int))
        obj = auc + 0.35 * bal
        if obj > best_obj:
            best_obj = obj
            best_w = w
    return np.asarray(best_w, dtype=np.float64)


def nested_oof_ensemble(P, y, archs, cv_folds=5, seed=42, symmetric_thresh=True):
    """
    Evaluate Weighted Soft-Voting and Logistic Meta-Stacking strictly out-of-fold
    so ensemble weight optimization cannot leak validation labels.
    """
    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)

    oof_equal = P.mean(axis=1)
    oof_weighted = np.zeros(len(y), dtype=np.float64)
    oof_stacked = np.zeros(len(y), dtype=np.float64)
    fold_weights = []

    for tr_idx, va_idx in skf.split(P, y):
        w_fold = optimize_simplex_weights(P[tr_idx], y[tr_idx], seed=seed)
        fold_weights.append(w_fold)
        oof_weighted[va_idx] = P[va_idx] @ w_fold

        meta = LogisticRegression(C=0.5, class_weight="balanced", max_iter=1000)
        meta.fit(P[tr_idx], y[tr_idx])
        oof_stacked[va_idx] = meta.predict_proba(P[va_idx])[:, 1]

    avg_weights = np.mean(fold_weights, axis=0)
    avg_weights = avg_weights / avg_weights.sum()

    results = {}
    for name, probs in [
        ("Equal_SoftVote", oof_equal),
        ("Importance_Weighted_Ensemble", oof_weighted),
        ("Meta_Stacking_Ensemble", oof_stacked),
    ]:
        th, _ = calibrate_threshold(probs, y, symmetric=symmetric_thresh)
        results[name] = (probs, compute_metrics(y, probs, th))

    # Pick the ensemble method with highest ROC-AUC + 0.5*Balanced_Accuracy
    best_name = max(
        results.keys(),
        key=lambda k: results[k][1]["ROC_AUC"] + 0.5 * results[k][1]["Balanced_Accuracy"],
    )
    return best_name, results, dict(zip(archs, avg_weights.tolist()))


def plot_ensemble_roc_and_bars(y, oof_dict, best_ens_name, plots_dir):
    # 1. Multi-model ROC comparison
    fig, ax = plt.subplots(figsize=(7, 5.5))
    fig.patch.set_facecolor("#07090e")
    ax.set_facecolor("#07090e")

    palette = ["#3b82f6", "#8b5cf6", "#10b981", "#f59e0b", "#06b6d4"]
    for idx, (label, (probs, metrics)) in enumerate(oof_dict.items()):
        fpr, tpr, _ = roc_curve(y, probs)
        is_ens = (label == best_ens_name)
        ax.plot(
            fpr, tpr,
            color="#06b6d4" if is_ens else palette[idx % len(palette)],
            lw=3.2 if is_ens else 1.8,
            ls="-" if is_ens else "--",
            label=f"{label} (AUC={metrics['ROC_AUC']:.3f}, Acc={metrics['Accuracy']*100:.1f}%)",
        )
    ax.plot([0, 1], [0, 1], color="#64748b", lw=1.2, ls=":")
    ax.set_title("③ Multi-Model vs Unified Ensemble ROC Curve", color="#f8fafc", fontsize=12, fontweight="bold")
    ax.set_xlabel("False Positive Rate (1 - Specificity)", color="#94a3b8")
    ax.set_ylabel("True Positive Rate (Recall)", color="#94a3b8")
    ax.tick_params(colors="#94a3b8")
    ax.grid(True, color="#1e293b", ls=":")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc", fontsize=8.5)
    plt.tight_layout()
    save_plot(fig, "plot3_roc_curve.png", plots_dir=plots_dir)
    plt.close(fig)

    # 2. Bar comparison chart
    names = list(oof_dict.keys())
    accs = [oof_dict[n][1]["Accuracy"] * 100.0 for n in names]
    bals = [oof_dict[n][1]["Balanced_Accuracy"] * 100.0 for n in names]
    aucs = [oof_dict[n][1]["ROC_AUC"] * 100.0 for n in names]

    x = np.arange(len(names))
    w = 0.26
    fig, ax = plt.subplots(figsize=(10, 5))
    fig.patch.set_facecolor("#07090e")
    ax.set_facecolor("#07090e")
    ax.bar(x - w, accs, width=w, color="#3b82f6", label="Accuracy (%)")
    ax.bar(x, bals, width=w, color="#10b981", label="Balanced Acc (%)")
    ax.bar(x + w, aucs, width=w, color="#06b6d4", label="ROC-AUC (×100)")
    ax.set_xticks(x)
    ax.set_xticklabels(names, color="#f8fafc", fontsize=9, rotation=15, ha="right")
    ax.set_ylabel("Score (%)", color="#94a3b8")
    ax.set_title("Individual Models vs Unified Ensemble (5-Fold OOF)", color="#f8fafc", fontsize=12, fontweight="bold")
    ax.tick_params(colors="#94a3b8")
    ax.grid(True, axis="y", color="#1e293b", ls=":")
    ax.legend(facecolor="#0f172a", edgecolor="#334155", labelcolor="#f8fafc")
    plt.tight_layout()
    save_plot(fig, "ensemble_comparison.png", plots_dir=plots_dir)
    plt.close(fig)


def train_ensemble(
    models_list       = ("convnext_tiny", "swin_t", "resnet18", "vit_b_16"),
    data_dir          = None,
    cache_dir         = None,
    output_dir        = None,
    min_depth         = 80,
    view_mode         = "ortho",
    cv_folds          = 5,
    epochs            = 20,
    batch_size        = 8,
    warmup_epochs     = 6,
    ft_warmup_epochs  = 2,
    early_stop        = 5,
    unfreeze_blocks   = "llrd",
    llrd_mid_mult     = 0.25,
    backbone_lr       = 1e-5,
    head_lr           = 2e-4,
    weight_decay      = 5e-2,
    drop_path_rate    = 0.2,
    mixup_alpha       = 0.15,
    pd_loss_weight    = 1.0,
    focal_gamma       = 0.0,
    use_view_attention = True,
    symmetric_thresh  = True,
    num_workers       = 2,
    seed              = 42,
    resume            = True,
):
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = resolve_training_device()

    out_root = Path(output_dir) if output_dir else (Path(__file__).resolve().parent.parent / "data" / "ensemble")
    plots_dir = out_root / "plots"
    models_dir = out_root / "models"
    out_root.mkdir(parents=True, exist_ok=True)
    plots_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    resolved_data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
    cache_name = f"{view_mode}_cache_d{min_depth}"
    default_cache = Path(f"/content/{cache_name}") if Path("/content").exists() else (resolved_data_dir.parent / cache_name)
    resolved_cache_dir = Path(cache_dir) if cache_dir else default_cache

    valid_ids, valid_labels, _ = load_clean_subjects(resolved_data_dir, min_depth)
    if len(valid_ids) < 20:
        raise FileNotFoundError(f"Only {len(valid_ids)} subjects with min_depth>={min_depth} found in '{resolved_data_dir}'.")

    labels_dict = dict(zip(valid_ids, valid_labels))
    print(f"Ensemble Training on {device} | Subjects={len(valid_ids)} (PD={sum(valid_labels)}, HC={len(valid_labels)-sum(valid_labels)}) | Models={list(models_list)}")
    if device.type == "cpu":
        print("WARNING: Running on CPU! In Google Colab, select Runtime -> Change runtime type -> T4 GPU or v5e-1 TPU for ~20-50x faster training.")
    memory_cache = preload_slice_cache(valid_ids, resolved_data_dir, resolved_cache_dir, view_mode=view_mode)

    skf = StratifiedKFold(n_splits=cv_folds, shuffle=True, random_state=seed)
    splits_list = list(skf.split(valid_ids, valid_labels))

    oof_by_arch = {}
    targets_ref = None
    best_state_dicts = {}

    for arch in models_list:
        arch_dir = models_dir / arch
        arch_dir.mkdir(parents=True, exist_ok=True)
        oof_cache = arch_dir / "oof_results.npz"
        best_arch_ckpt = arch_dir / f"best_{arch}.pth"

        if resume and oof_cache.exists() and best_arch_ckpt.exists():
            data = np.load(oof_cache)
            oof_probs = data["probs"]
            oof_targets = data["targets"]
            print(f"\n[Resume] Loaded cached 5-fold OOF for {arch} (AUC={roc_auc_score(oof_targets, oof_probs):.4f})")
        else:
            all_probs, all_targets = [], []
            best_fold_auc = -1.0
            for fold_idx, (tr_idx, va_idx) in enumerate(splits_list, 1):
                tr_ids = [valid_ids[i] for i in tr_idx]
                va_ids = [valid_ids[i] for i in va_idx]
                fold_ckpt = arch_dir / f"{arch}_fold{fold_idx}.pth"

                f_probs, f_targets, f_auc, _ = train_single_fold(
                    tr_ids, va_ids, labels_dict, resolved_data_dir, resolved_cache_dir,
                    device, epochs, batch_size, warmup_epochs, early_stop,
                    num_workers, mixup_alpha, view_mode, fold_ckpt,
                    arch=arch, fold_label=f"{arch} | Fold {fold_idx}/{cv_folds}",
                    unfreeze_blocks=unfreeze_blocks, drop_path_rate=drop_path_rate,
                    backbone_lr=backbone_lr, head_lr=head_lr, weight_decay=weight_decay,
                    ft_warmup_epochs=ft_warmup_epochs, pd_loss_weight=pd_loss_weight,
                    focal_gamma=focal_gamma, use_view_attention=use_view_attention,
                    llrd_mid_mult=llrd_mid_mult, memory_cache=memory_cache,
                )
                all_probs.append(f_probs)
                all_targets.append(f_targets)
                if f_auc >= best_fold_auc:
                    best_fold_auc = f_auc
                    shutil.copy2(fold_ckpt, best_arch_ckpt)

            oof_probs = np.concatenate(all_probs)
            oof_targets = np.concatenate(all_targets)
            np.savez(oof_cache, probs=oof_probs, targets=oof_targets)

        if targets_ref is None:
            targets_ref = oof_targets
        th_ind, _ = calibrate_threshold(oof_probs, oof_targets, symmetric=symmetric_thresh)
        oof_by_arch[arch] = (oof_probs, compute_metrics(oof_targets, oof_probs, th_ind))
        best_state_dicts[arch] = torch.load(best_arch_ckpt, map_location="cpu")

    # Build OOF matrix [N, M] and run strictly out-of-fold ensemble evaluation
    archs = list(models_list)
    P = np.column_stack([oof_by_arch[a][0] for a in archs])
    best_ens_name, ens_results, learned_weights = nested_oof_ensemble(
        P, targets_ref, archs, cv_folds=cv_folds, seed=seed, symmetric_thresh=symmetric_thresh
    )

    best_ens_probs, best_ens_metrics = ens_results[best_ens_name]
    all_summary = dict(oof_by_arch)
    all_summary.update(ens_results)

    print("\n" + "=" * 86)
    print("  NEUROLENS AI — INDIVIDUAL BACKBONES vs UNIFIED ENSEMBLE (5-FOLD OOF)")
    print("=" * 86)
    rows = []
    for name, (_, m) in all_summary.items():
        print(
            f"  {name:30s} | Acc={m['Accuracy']*100:5.2f}% | BalAcc={m['Balanced_Accuracy']*100:5.2f}% | "
            f"Rec={m['Recall_Sensitivity']*100:5.2f}% | Spec={m['Specificity']*100:5.2f}% | "
            f"AUC={m['ROC_AUC']:.4f} | Th={m['Threshold']:.2f}"
        )
        rows.append({"Model": name, **m})
    print("-" * 86)
    print("  Learned Model Importance Weights:")
    for arch, w in learned_weights.items():
        print(f"    - {arch:16s}: {w*100:5.1f}%  (weight={w:.4f})")
    print("=" * 86)

    # Save unified NeuroLensEnsemble checkpoint
    ensemble_ckpt_path = out_root / "best_ensemble.pth"
    torch.save({
        "archs": archs,
        "weights": learned_weights,
        "threshold": best_ens_metrics["Threshold"],
        "use_view_attention": use_view_attention,
        "dropout_rate": 0.5,
        "best_strategy": best_ens_name,
        "oof_metrics": best_ens_metrics,
        "state_dicts": best_state_dicts,
    }, ensemble_ckpt_path)

    pd.DataFrame(rows).to_csv(out_root / "ensemble_comparison.csv", index=False)
    pd.DataFrame([{"Architecture": best_ens_name, **best_ens_metrics}]).to_csv(
        out_root / "midsem_test_metrics.csv", index=False
    )

    best_preds = (best_ens_probs >= best_ens_metrics["Threshold"]).astype(int)
    cm = confusion_matrix(targets_ref, best_preds, labels=[0, 1])
    plot_confusion_matrix_heatmap(cm, plots_dir=plots_dir, title=f"④ {best_ens_name} Confusion Matrix")
    plot_ensemble_roc_and_bars(targets_ref, {**oof_by_arch, best_ens_name: (best_ens_probs, best_ens_metrics)}, best_ens_name, plots_dir)

    print(f"\nUnified Ensemble saved to: {ensemble_ckpt_path}")
    return ensemble_ckpt_path, best_ens_metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train unified multi-backbone ensemble for NeuroLens AI.")
    parser.add_argument("--models", nargs="+", default=["convnext_tiny", "swin_t", "resnet18", "vit_b_16"], choices=list(NeuroLensBackbone.SUPPORTED_ARCHS))
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--cache-dir", type=str, default=None)
    parser.add_argument("--output-dir", type=str, default=None)
    parser.add_argument("--min-depth", type=int, default=80)
    parser.add_argument("--view-mode", type=str, default="ortho", choices=["ortho", "axial"])
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--warmup-epochs", type=int, default=6)
    parser.add_argument("--ft-warmup-epochs", type=int, default=2)
    parser.add_argument("--early-stop", type=int, default=5)
    parser.add_argument("--unfreeze-blocks", type=str, default="llrd", choices=["last1", "last2", "stage4", "llrd", "stage3_4"])
    parser.add_argument("--llrd-mid-mult", type=float, default=0.25)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--head-lr", type=float, default=2e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-2)
    parser.add_argument("--drop-path-rate", type=float, default=0.2)
    parser.add_argument("--mixup-alpha", type=float, default=0.15)
    parser.add_argument("--pd-loss-weight", type=float, default=1.0)
    parser.add_argument("--focal-gamma", type=float, default=0.0)
    parser.add_argument("--use-view-attention", action="store_true")
    parser.add_argument("--symmetric-thresh", action="store_true")
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-resume", action="store_true")
    args = parser.parse_args()

    train_ensemble(
        models_list        = tuple(args.models),
        data_dir           = args.data_dir,
        cache_dir          = args.cache_dir,
        output_dir         = args.output_dir,
        min_depth          = args.min_depth,
        view_mode          = args.view_mode,
        cv_folds           = args.cv_folds,
        epochs             = args.epochs,
        batch_size         = args.batch_size,
        warmup_epochs      = args.warmup_epochs,
        ft_warmup_epochs   = args.ft_warmup_epochs,
        early_stop         = args.early_stop,
        unfreeze_blocks    = args.unfreeze_blocks,
        llrd_mid_mult      = args.llrd_mid_mult,
        backbone_lr        = args.backbone_lr,
        head_lr            = args.head_lr,
        weight_decay       = args.weight_decay,
        drop_path_rate     = args.drop_path_rate,
        mixup_alpha        = args.mixup_alpha,
        pd_loss_weight     = args.pd_loss_weight,
        focal_gamma        = args.focal_gamma,
        use_view_attention = args.use_view_attention,
        symmetric_thresh   = args.symmetric_thresh,
        num_workers        = args.num_workers,
        seed               = args.seed,
        resume             = not args.no_resume,
    )
