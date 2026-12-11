"""
5-Fold Stratified Cross-Validation Benchmark for NeuroLens AI (ConvNeXt-Tiny).
Tests ConvNeXt-Tiny frozen representations across anatomical views
(Central3, Ortho3, All6, All6+Stats) on ALL valid subjects.
"""

import os
import sys
import argparse
from pathlib import Path

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torchvision.transforms as T
from PIL import Image
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    confusion_matrix,
    f1_score,
    recall_score,
    roc_auc_score,
)

from src.dataset import find_manifest_csv, find_nifti_processed_dir
from src.model import build_model


def normalize_2d(slice_2d):
    slice_2d = np.flipud(slice_2d)
    mask = slice_2d > 0
    if np.any(mask):
        p1, p99 = np.percentile(slice_2d[mask], (1, 99))
        norm = np.clip((slice_2d - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)
        norm[~mask] = 0.0
    else:
        norm = np.zeros_like(slice_2d, dtype=np.float32)
    return (norm * 255.0).astype(np.uint8)


def extract_orthoview_triplets(nifti_path):
    """
    Extract 3 orthogonal mid-brain triplets (Axial-Z, Coronal-Y, Sagittal-X)
    plus basic 3D brain volume intensity statistics.
    """
    img = sitk.ReadImage(str(nifti_path))
    arr = sitk.GetArrayFromImage(img)  # [Z, Y, X] in RAS
    nz, ny, nx = arr.shape

    def make_triplet(axis):
        d = arr.shape[axis]
        c = d // 2
        step = max(1, d // 40)
        idxs = [max(0, c - step), c, min(d - 1, c + step)]
        slices = []
        for idx in idxs:
            if axis == 0:
                s = arr[idx, :, :]
            elif axis == 1:
                s = arr[:, idx, :]
            else:
                s = arr[:, :, idx]
            slices.append(normalize_2d(s))
        stacked = np.stack(slices, axis=-1)
        return np.array(Image.fromarray(stacked).resize((224, 224), Image.BILINEAR))

    ax = make_triplet(0)
    cor = make_triplet(1)
    sag = make_triplet(2)

    if nx < min(nz, ny):
        main_axis = 2
    elif nz < min(ny, nx):
        main_axis = 0
    else:
        main_axis = 2
    dm = arr.shape[main_axis]
    step_m = max(1, dm // 40)
    central_stacks = []
    for frac in (0.42, 0.50, 0.58):
        c = int(round(frac * (dm - 1)))
        idxs = [max(0, c - step_m), c, min(dm - 1, c + step_m)]
        sl = []
        for idx in idxs:
            if main_axis == 0:
                s = arr[idx, :, :]
            elif main_axis == 1:
                s = arr[:, idx, :]
            else:
                s = arr[:, :, idx]
            sl.append(normalize_2d(s))
        st = np.stack(sl, axis=-1)
        central_stacks.append(np.array(Image.fromarray(st).resize((224, 224), Image.BILINEAR)))

    brain = arr[arr > 0]
    if brain.size > 0:
        stats = np.array([
            float(brain.size) / float(arr.size),
            float(np.mean(brain)),
            float(np.std(brain)),
            float(np.percentile(brain, 10)),
            float(np.percentile(brain, 50)),
            float(np.percentile(brain, 90)),
            float(nz), float(ny), float(nx),
        ], dtype=np.float32)
    else:
        stats = np.zeros(9, dtype=np.float32)

    return np.stack([ax, cor, sag] + central_stacks, axis=0), stats  # [6, 224, 224, 3], [9]


def get_feature_extractor(device):
    model = build_model(num_classes=2, pretrained=True, device=device, arch="convnext_tiny", drop_path_rate=0.0)
    model.eval()
    return model


def evaluate_5fold_cv(X, y, name, class_weight=None):
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    best_auc_mean = -1.0
    best_summary = None

    for c_val in [0.005, 0.01, 0.05, 0.1, 0.5, 1.0]:
        oof_probs = np.zeros(len(y), dtype=np.float64)
        for tr_idx, va_idx in skf.split(X, y):
            scaler = StandardScaler()
            X_tr = scaler.fit_transform(X[tr_idx])
            X_va = scaler.transform(X[va_idx])
            clf = LogisticRegression(C=c_val, max_iter=2000, class_weight=class_weight or "balanced")
            clf.fit(X_tr, y[tr_idx])
            oof_probs[va_idx] = clf.predict_proba(X_va)[:, 1]

        auc = roc_auc_score(y, oof_probs)
        best_th, best_score = 0.5, -1.0
        for th in np.linspace(0.30, 0.70, 41):
            preds = (oof_probs >= th).astype(int)
            bal = balanced_accuracy_score(y, preds)
            rec = recall_score(y, preds, zero_division=0)
            cm = confusion_matrix(y, preds, labels=[0, 1])
            spec = cm[0, 0] / (cm[0, 0] + cm[0, 1] + 1e-8)
            score = bal + 0.10 * rec + 0.20 * min(rec, spec)
            if score > best_score:
                best_score = score
                best_th = th

        preds = (oof_probs >= best_th).astype(int)
        acc = accuracy_score(y, preds)
        bal = balanced_accuracy_score(y, preds)
        rec = recall_score(y, preds, zero_division=0)
        cm = confusion_matrix(y, preds, labels=[0, 1])
        spec = cm[0, 0] / (cm[0, 0] + cm[0, 1] + 1e-8)
        f1 = f1_score(y, preds, zero_division=0)

        if auc > best_auc_mean:
            best_auc_mean = auc
            best_summary = (c_val, best_th, acc, bal, rec, spec, f1, auc, cm)

    c_val, th, acc, bal, rec, spec, f1, auc, _ = best_summary
    print(
        f"[{name:28s}] C={c_val:<5} th={th:.2f} | "
        f"Acc={acc*100:5.1f}% | BalAcc={bal*100:5.1f}% | "
        f"Rec={rec*100:5.1f}% | Spec={spec*100:5.1f}% | F1={f1:.3f} | OOF-AUC={auc:.4f}"
    )


def main():
    parser = argparse.ArgumentParser(description="5-Fold CV feature benchmark for ConvNeXt-Tiny.")
    parser.add_argument("--data-dir", type=str, default=None)
    parser.add_argument("--min-depth", type=int, default=80)
    args = parser.parse_args()

    data_dir = Path(args.data_dir) if args.data_dir else find_nifti_processed_dir()
    manifest = pd.read_csv(find_manifest_csv())
    diag_map = {str(r["subject_id"]): (1 if "Parkinson" in str(r["diagnosis"]) else 0) for _, r in manifest.iterrows()}

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Running ConvNeXt-Tiny 5-Fold CV Benchmark on {device} | data_dir={data_dir} | min_depth={args.min_depth}")

    subjects, views_list, stats_list, labels = [], [], [], []
    reader = sitk.ImageFileReader()
    nifti_files = sorted(data_dir.glob("*_prep.nii.gz"))

    for p in nifti_files:
        sub = p.name.replace("_prep.nii.gz", "")
        if sub not in diag_map:
            continue
        try:
            reader.SetFileName(str(p))
            reader.ReadImageInformation()
            if min(reader.GetSize()) < args.min_depth:
                continue
            v_arr, st = extract_orthoview_triplets(p)
            subjects.append(sub)
            views_list.append(v_arr)
            stats_list.append(st)
            labels.append(diag_map[sub])
        except Exception:
            continue

    y = np.array(labels, dtype=np.int64)
    X_stats = np.stack(stats_list, axis=0)
    print(f"Loaded {len(y)} valid subjects (PD={int(y.sum())}, HC={int((1-y).sum())}).")

    tf = T.Compose([
        T.ToTensor(),
        T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
    ])

    evaluate_5fold_cv(X_stats, y, "3D Brain Stats Only")

    extractor = get_feature_extractor(device)
    feats_central, feats_ortho, feats_all = [], [], []
    with torch.no_grad():
        for v_arr in views_list:
            batch = torch.stack([tf(v_arr[k]) for k in range(v_arr.shape[0])], dim=0).to(device)
            emb = extractor.extract_features(batch).cpu().numpy()  # [6, 768]
            feats_ortho.append(emb[:3].mean(axis=0))
            feats_central.append(emb[3:].mean(axis=0))
            feats_all.append(emb.mean(axis=0))

    X_ortho = np.stack(feats_ortho, axis=0)
    X_central = np.stack(feats_central, axis=0)
    X_all = np.stack(feats_all, axis=0)

    evaluate_5fold_cv(X_central, y, "convnext_tiny (Central3)")
    evaluate_5fold_cv(X_ortho, y, "convnext_tiny (Ortho3)")
    evaluate_5fold_cv(X_all, y, "convnext_tiny (All6)")
    evaluate_5fold_cv(np.hstack([X_all, X_stats]), y, "convnext_tiny (All6+Stats)")


if __name__ == "__main__":
    main()
