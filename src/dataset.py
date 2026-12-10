import json
from pathlib import Path
import numpy as np
import pandas as pd
import SimpleITK as sitk
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

BASE_DIR = Path(__file__).resolve().parent.parent


def find_manifest_csv():
    candidates = [
        BASE_DIR / "data" / "EDI_PPMI_9_21_2026.csv",
        Path("/content/EDI_PPMI_9_21_2026.csv"),
        Path("/content/drive/MyDrive/EDI_PPMI_9_21_2026.csv"),
        Path("/content/drive/MyDrive/NeuroLens_Data/EDI_PPMI_9_21_2026.csv"),
    ]
    for p in candidates:
        if p.exists():
            return p
    for root in [Path("/content"), Path("/content/drive/MyDrive")]:
        if root.exists():
            matches = list(root.rglob("EDI_PPMI_9_21_2026.csv"))
            if matches:
                return matches[0]
    raise FileNotFoundError("Could not locate EDI_PPMI_9_21_2026.csv")


def find_nifti_processed_dir():
    candidates = [
        Path("/content/nifti_processed"),
        BASE_DIR / "data" / "nifti_processed",
        Path("/content/drive/MyDrive/nifti_processed"),
    ]
    for p in candidates:
        if p.exists() and any(p.glob("*_prep.nii.gz")):
            return p
    raise FileNotFoundError("Could not locate nifti_processed directory")


def _extract_subject_bag_uint8(nii_path, view_mode="ortho", img_size=224):
    img = sitk.ReadImage(str(nii_path))
    arr = sitk.GetArrayFromImage(img).astype(np.float32)  # (D, H, W)

    nz = arr[arr > 0]
    if nz.size > 0:
        lo, hi = np.percentile(nz, [1.0, 99.5])
        if hi > lo:
            arr = np.clip(arr, lo, hi)
            arr = (arr - lo) / (hi - lo)
        else:
            arr = np.zeros_like(arr)
    else:
        arr = np.zeros_like(arr)

    d, h, w = arr.shape
    fracs = (0.42, 0.50, 0.58)
    triplets = []

    def make_triplet(axis, idx):
        size = (d, h, w)[axis]
        i0 = max(0, min(size - 1, idx - 1))
        i1 = max(0, min(size - 1, idx))
        i2 = max(0, min(size - 1, idx + 1))
        if axis == 0:
            sl = np.stack([arr[i0, :, :], arr[i1, :, :], arr[i2, :, :]], axis=0)
        elif axis == 1:
            sl = np.stack([arr[:, i0, :], arr[:, i1, :], arr[:, i2, :]], axis=0)
        else:
            sl = np.stack([arr[:, :, i0], arr[:, :, i1], arr[:, :, i2]], axis=0)
        t = torch.from_numpy(sl).unsqueeze(0)  # (1, 3, H_p, W_p)
        t = F.interpolate(t, size=(img_size, img_size), mode="bilinear", align_corners=False).squeeze(0)
        return (t.clamp(0.0, 1.0) * 255.0).to(torch.uint8)

    axes = (0, 1, 2) if view_mode == "ortho" else (0,)
    for ax in axes:
        dim_len = (d, h, w)[ax]
        for f in fracs:
            triplets.append(make_triplet(ax, int(round(dim_len * f))))

    return torch.stack(triplets, dim=0)  # (K, 3, 224, 224) uint8


class MRISliceDataset(Dataset):
    def __init__(
        self,
        subject_ids,
        labels_dict,
        data_dir=None,
        cache_dir=None,
        is_train=False,
        bag_mode=True,
        view_mode="ortho",
    ):
        self.subject_ids = [str(s) for s in subject_ids]
        self.labels_dict = labels_dict
        self.data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
        self.cache_dir = Path(cache_dir) if cache_dir else (BASE_DIR / "data" / f"{view_mode}_cache")
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.is_train = is_train
        self.bag_mode = bag_mode
        self.view_mode = view_mode

        self.mean = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float32).view(1, 3, 1, 1)
        self.std = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float32).view(1, 3, 1, 1)

        missing = [s for s in self.subject_ids if not (self.cache_dir / f"{s}.pt").exists()]
        if missing:
            print(f"Building fast '{self.view_mode}' slice cache for {len(missing)} subjects in '{self.cache_dir}'...")
            for idx, sub in enumerate(missing, 1):
                nii_path = self.data_dir / f"{sub}_prep.nii.gz"
                bag = _extract_subject_bag_uint8(nii_path, view_mode=self.view_mode)
                torch.save(bag, self.cache_dir / f"{sub}.pt")
                if idx % 50 == 0 or idx == len(missing):
                    print(f"  Cached {idx}/{len(missing)} subjects...")

    def __len__(self):
        return len(self.subject_ids)

    def _load_bag(self, idx):
        sub = self.subject_ids[idx]
        bag = torch.load(self.cache_dir / f"{sub}.pt", weights_only=True).to(torch.float32) / 255.0
        return bag, int(self.labels_dict[sub])

    def _normalize(self, bag):
        return (bag - self.mean) / self.std

    def __getitem__(self, idx):
        bag, label = self._load_bag(idx)
        if self.is_train:
            if torch.rand(1).item() < 0.5:
                bag = torch.flip(bag, dims=[-1])
            contrast = 0.9 + 0.2 * torch.rand(1).item()
            brightness = -0.05 + 0.10 * torch.rand(1).item()
            bag = (bag * contrast + brightness).clamp(0.0, 1.0)
        return self._normalize(bag), torch.tensor(label, dtype=torch.long)

    def get_volume_triplets(self, idx):
        bag, label = self._load_bag(idx)
        return self._normalize(bag), torch.tensor(label, dtype=torch.long)


def create_patient_level_splits(seed=42):
    manifest = pd.read_csv(find_manifest_csv())
    data_dir = find_nifti_processed_dir()
    subs, labels = [], {}
    for _, row in manifest.iterrows():
        sub = str(row["subject_id"]).strip()
        if (data_dir / f"{sub}_prep.nii.gz").exists():
            subs.append(sub)
            labels[sub] = 1 if "Parkinson" in str(row["diagnosis"]) else 0
    rng = np.random.default_rng(seed)
    subs = np.array(subs)
    rng.shuffle(subs)
    n = len(subs)
    n_tr, n_va = int(0.7 * n), int(0.15 * n)
    splits = {
        "train": subs[:n_tr].tolist(),
        "val": subs[n_tr:n_tr + n_va].tolist(),
        "test": subs[n_tr + n_va:].tolist(),
        "labels": labels,
    }
    out = BASE_DIR / "data" / "dataset_splits.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(splits, indent=2))
    return splits
