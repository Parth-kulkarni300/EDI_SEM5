import os
import json
import numpy as np
import pandas as pd
from pathlib import Path
import SimpleITK as sitk
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.model_selection import train_test_split
import torchvision.transforms as T

BASE_DIR = Path(__file__).resolve().parent.parent

def find_summary_csv():
    candidates = [
        BASE_DIR / "data" / "preprocessing_summary.csv",
        Path("d:/SEM5_EDI/data/preprocessing_summary.csv"),
        Path("d:/EDI_PPMI_dataset/data/preprocessing_summary.csv")
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

def find_ppmi_dir():
    candidates = [
        BASE_DIR / "PPMI",
        Path("d:/EDI_PPMI_dataset/PPMI"),
        BASE_DIR / "raw_dataset" / "PPMI",
        Path("d:/SEM5_EDI/raw_dataset/PPMI")
    ]
    for c in candidates:
        if c.exists() and len(os.listdir(c)) > 0:
            return c
    return candidates[0]

def find_manifest_csv():
    candidates = [
        BASE_DIR / "dataset_manifest.csv",
        Path("d:/SEM5_EDI/dataset_manifest.csv"),
        Path("d:/EDI_PPMI_dataset/dataset_manifest.csv")
    ]
    for c in candidates:
        if c.exists():
            return c
    return candidates[0]

def get_slice_axis(arr):
    """Identify the slice depth axis (typically the smallest spatial dimension)."""
    shape = arr.shape
    if shape[2] < min(shape[0], shape[1]):
        return 2
    if shape[0] < min(shape[1], shape[2]):
        return 0
    return 2


def extract_aligned_slice(arr, slice_idx, slice_axis=None):
    """
    Extract an upright 2D brain slice matching app.py orientation & 1st-99th percentile contrast.
    """
    if slice_axis is None:
        slice_axis = get_slice_axis(arr)
    depth = arr.shape[slice_axis]
    slice_idx = max(0, min(depth - 1, int(slice_idx)))

    if slice_axis == 2:
        slice_2d = arr[:, :, slice_idx]
    elif slice_axis == 0:
        slice_2d = arr[slice_idx, :, :]
    else:
        slice_2d = arr[:, slice_idx, :]

    # Flip vertically to ensure upright anatomical head orientation (matches app.py)
    slice_2d = np.flipud(slice_2d)

    mask = slice_2d > 0
    if np.any(mask):
        p1, p99 = np.percentile(slice_2d[mask], (1, 99))
        norm = np.clip((slice_2d - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)
        norm[~mask] = 0.0
    else:
        norm = np.zeros_like(slice_2d, dtype=np.float32)
    return norm.astype(np.float32)


def extract_triplet_stack(arr, center_idx, slice_axis=None, step=2):
    """Extract 3 adjacent slices around center_idx stacked as [H, W, 3] uint8."""
    if slice_axis is None:
        slice_axis = get_slice_axis(arr)
    depth = arr.shape[slice_axis]
    c = max(0, min(depth - 1, int(center_idx)))
    s1 = extract_aligned_slice(arr, max(0, c - step), slice_axis)
    s2 = extract_aligned_slice(arr, c, slice_axis)
    s3 = extract_aligned_slice(arr, min(depth - 1, c + step), slice_axis)
    stacked = np.stack([s1, s2, s3], axis=-1)
    return (stacked * 255.0).astype(np.uint8)


def create_patient_level_splits(manifest_csv=None,
                                ppmi_dir=None,
                                summary_csv=None,
                                out_json=None,
                                data_dir=None,
                                min_depth=30,
                                seed=42):
    """
    Creates strict patient/subject level train/val/test splits to avoid data leakage.
    Filters out heavily squashed volumes (< min_depth slices), keeps val/test 50/50,
    and uses all remaining valid subjects for training.
    """
    if manifest_csv is None:
        manifest_csv = find_manifest_csv()
    if ppmi_dir is None:
        ppmi_dir = find_ppmi_dir()
    if summary_csv is None:
        summary_csv = find_summary_csv()
    if out_json is None:
        out_json = BASE_DIR / "data" / "dataset_splits.json"

    manifest = pd.read_csv(manifest_csv)
    resolved_data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()

    valid_subjects = set()
    if resolved_data_dir.exists() and any(resolved_data_dir.glob("*_prep.nii.gz")):
        reader = sitk.ImageFileReader()
        for p in sorted(resolved_data_dir.glob("*_prep.nii.gz")):
            sub = p.name.replace("_prep.nii.gz", "")
            try:
                reader.SetFileName(str(p))
                reader.ReadImageInformation()
                if min(reader.GetSize()) >= min_depth:
                    valid_subjects.add(sub)
            except Exception:
                continue
    elif os.path.exists(summary_csv):
        summary_df = pd.read_csv(summary_csv)
        for _, row in summary_df.iterrows():
            sub = str(row["subject_id"]).strip()
            prep_size_str = str(row["prep_size"])
            try:
                dims = [int(x.strip()) for x in prep_size_str.strip("()[]").split(",") if x.strip()]
                if min(dims) >= min_depth:
                    valid_subjects.add(sub)
            except Exception:
                valid_subjects.add(sub)
    else:
        valid_subjects = set(os.listdir(ppmi_dir))

    records = []
    for sub in sorted(valid_subjects):
        match = manifest[manifest["subject_id"].astype(str) == str(sub)]
        if len(match) > 0:
            diag_str = str(match.iloc[0]["diagnosis"])
            label = 1 if "Parkinson" in diag_str else 0
        else:
            continue
        records.append({"subject_id": sub, "diagnosis": diag_str, "label": label})

    df = pd.DataFrame(records).drop_duplicates(subset=["subject_id"])

    # Keep Val and Test balanced 50/50, and use ALL remaining subjects for Train
    df_pd = df[df["label"] == 1].sample(frac=1.0, random_state=seed).reset_index(drop=True)
    df_hc = df[df["label"] == 0].sample(frac=1.0, random_state=seed).reset_index(drop=True)

    n_eval_per_class = max(10, min(len(df_hc) // 5, 20))
    val_df = pd.concat([df_pd.iloc[:n_eval_per_class], df_hc.iloc[:n_eval_per_class]]).sample(frac=1.0, random_state=seed)
    test_df = pd.concat([
        df_pd.iloc[n_eval_per_class:2 * n_eval_per_class],
        df_hc.iloc[n_eval_per_class:2 * n_eval_per_class],
    ]).sample(frac=1.0, random_state=seed)
    train_df = pd.concat([
        df_pd.iloc[2 * n_eval_per_class:],
        df_hc.iloc[2 * n_eval_per_class:],
    ]).sample(frac=1.0, random_state=seed)

    all_used = pd.concat([train_df, val_df, test_df])
    splits = {
        "train": train_df["subject_id"].tolist(),
        "val": val_df["subject_id"].tolist(),
        "test": test_df["subject_id"].tolist(),
        "labels": dict(zip(all_used["subject_id"], all_used["label"]))
    }

    out_path = Path(out_json)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(splits, f, indent=2)

    print(f"Patient-level splits created ({len(all_used)} subjects total):")
    print(f"  Train subjects: {len(splits['train'])} (PD: {train_df['label'].sum()}, HC: {len(train_df)-train_df['label'].sum()})")
    print(f"  Val subjects:   {len(splits['val'])} (PD: {val_df['label'].sum()}, HC: {len(val_df)-val_df['label'].sum()})")
    print(f"  Test subjects:  {len(splits['test'])} (PD: {test_df['label'].sum()}, HC: {len(test_df)-test_df['label'].sum()})")
    print(f"Saved splits to {out_json}")

    return splits

def find_nifti_processed_dir():
    env_dir = os.environ.get("NEUROLENS_DATA_DIR")
    candidates = []
    if env_dir:
        candidates.append(Path(env_dir))
    candidates.extend([
        BASE_DIR / "data" / "nifti_processed",
        Path("d:/EDI_PPMI_dataset/data/nifti_processed"),
    ])
    for c in candidates:
        if c.exists() and any(c.glob("*_prep.nii.gz")):
            return c
    return candidates[0]


SLICE_FRACS = (0.40, 0.45, 0.50, 0.55, 0.60)
ORTHO_FRACS = (0.45, 0.50, 0.55)


def extract_subject_ortho_uint8(nifti_path, fracs=ORTHO_FRACS, out_size=224):
    """
    Extract 3-plane orthogonal 2.5D triplets (Axial, Coronal, Sagittal) at multiple central depths.
    Returns [3 * len(fracs), out_size, out_size, 3] uint8 (9 views for default fracs).
    """
    from PIL import Image
    img = sitk.ReadImage(str(nifti_path))
    arr = sitk.GetArrayFromImage(img)  # [Z, Y, X] in RAS

    stacks = []
    for axis in (0, 1, 2):
        depth = arr.shape[axis]
        step = max(1, depth // 40)
        for frac in fracs:
            center = int(round(frac * (depth - 1)))
            triplet_u8 = extract_triplet_stack(arr, center, slice_axis=axis, step=step)
            if triplet_u8.shape[0] != out_size or triplet_u8.shape[1] != out_size:
                triplet_u8 = np.array(Image.fromarray(triplet_u8).resize((out_size, out_size), Image.BILINEAR))
            stacks.append(triplet_u8)
    return np.stack(stacks, axis=0)


def extract_subject_bag_uint8(nifti_path, fracs=SLICE_FRACS, out_size=224):
    """Read a preprocessed 3D NIfTI volume once and extract K upright 2.5D triplets [K, H, W, 3] uint8."""
    from PIL import Image
    img = sitk.ReadImage(str(nifti_path))
    arr = sitk.GetArrayFromImage(img)
    slice_axis = get_slice_axis(arr)
    depth = arr.shape[slice_axis]
    step = max(1, depth // 40)

    stacks = []
    for frac in fracs:
        center = int(round(frac * (depth - 1)))
        triplet_u8 = extract_triplet_stack(arr, center, slice_axis=slice_axis, step=step)
        if triplet_u8.shape[0] != out_size or triplet_u8.shape[1] != out_size:
            triplet_u8 = np.array(Image.fromarray(triplet_u8).resize((out_size, out_size), Image.BILINEAR))
        stacks.append(triplet_u8)
    return np.stack(stacks, axis=0)


def prepare_slice_cache(subject_ids, data_dir, cache_dir, fracs=SLICE_FRACS, view_mode="ortho"):
    """Pre-extract 2.5D slice bags to uncompressed .npy files for ~50x faster GPU training."""
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)

    missing = [s for s in subject_ids if not (cache_dir / f"{s}.npy").exists()]
    if not missing:
        return

    print(f"Building fast '{view_mode}' slice cache for {len(missing)} subjects in '{cache_dir}'...")
    for idx, sub_id in enumerate(missing, 1):
        nifti_path = data_dir / f"{sub_id}_prep.nii.gz"
        if not nifti_path.exists():
            nifti_path = Path("d:/EDI_PPMI_dataset/data/nifti_processed") / f"{sub_id}_prep.nii.gz"
        if not nifti_path.exists():
            continue
        if view_mode == "ortho":
            bag_u8 = extract_subject_ortho_uint8(nifti_path)
        else:
            bag_u8 = extract_subject_bag_uint8(nifti_path, fracs=fracs)
        np.save(cache_dir / f"{sub_id}.npy", bag_u8)
        if idx % 50 == 0 or idx == len(missing):
            print(f"  Cached {idx}/{len(missing)} subjects...")


def preload_slice_cache(subject_ids, data_dir, cache_dir, fracs=SLICE_FRACS, view_mode="ortho"):
    """
    Ensure .npy slice cache exists on disk and preload all [K, 3, 224, 224] uint8 tensors
    into RAM once so multi-fold / multi-model training has zero per-epoch disk I/O.
    """
    data_dir = Path(data_dir)
    cache_dir = Path(cache_dir)
    prepare_slice_cache(subject_ids, data_dir, cache_dir, fracs=fracs, view_mode=view_mode)

    memory_cache = {}
    total_bytes = 0
    for sub_id in subject_ids:
        cache_path = cache_dir / f"{sub_id}.npy"
        if cache_path.exists():
            bag_u8 = np.load(cache_path)
        else:
            nifti_path = data_dir / f"{sub_id}_prep.nii.gz"
            if not nifti_path.exists():
                nifti_path = Path("d:/EDI_PPMI_dataset/data/nifti_processed") / f"{sub_id}_prep.nii.gz"
            if not nifti_path.exists():
                continue
            bag_u8 = extract_subject_ortho_uint8(nifti_path) if view_mode == "ortho" else extract_subject_bag_uint8(nifti_path, fracs=fracs)

        # Store contiguous [K, 3, H, W] uint8 tensor in RAM (~1.35 MB per 9-view subject)
        t_chw = torch.from_numpy(np.ascontiguousarray(bag_u8.transpose(0, 3, 1, 2))).clone()
        memory_cache[sub_id] = t_chw
        total_bytes += t_chw.numel() * t_chw.element_size()

    print(f"Preloaded {len(memory_cache)} '{view_mode}' slice bags into RAM ({total_bytes / (1024 ** 2):.1f} MB).")
    return memory_cache


class MRISliceDataset(Dataset):
    """
    PyTorch Dataset loading 2.5D MRI slice bags [K, 3, 224, 224] per subject.
    Supports 'ortho' (Axial+Coronal+Sagittal) and 'axial' views with fast .npy & RAM caching.
    """
    def __init__(self, subject_ids, labels, data_dir=None, cache_dir=None, is_train=False, transform=None, strict=True, bag_mode=True, view_mode="ortho", memory_cache=None, raw_uint8=False):
        self.subject_ids = subject_ids
        self.labels = labels
        self.data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
        self.cache_dir = Path(cache_dir) if cache_dir else None
        self.is_train = is_train
        self.strict = strict
        self.bag_mode = bag_mode
        self.view_mode = view_mode
        self.memory_cache = memory_cache
        self.raw_uint8 = raw_uint8

        if self.strict and len(self.subject_ids) > 0 and self.memory_cache is None:
            missing = [s for s in self.subject_ids if not self._resolve_nifti_path(s).exists()]
            if len(missing) == len(self.subject_ids):
                raise FileNotFoundError(
                    f"No preprocessed NIfTI files (*_prep.nii.gz) found in '{self.data_dir}'. "
                    f"Pass --data-dir or set NEUROLENS_DATA_DIR to your nifti_processed folder."
                )

        if self.cache_dir is not None and len(self.subject_ids) > 0 and self.memory_cache is None:
            prepare_slice_cache(self.subject_ids, self.data_dir, self.cache_dir, view_mode=self.view_mode)

        if transform:
            self.transform = transform
        elif is_train:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize((224, 224)),
                T.RandomRotation(degrees=7),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.08, contrast=0.08),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize((224, 224)),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])

    def _resolve_nifti_path(self, sub_id):
        file_path = self.data_dir / f"{sub_id}_prep.nii.gz"
        if not file_path.exists():
            alt_path = Path("d:/EDI_PPMI_dataset/data/nifti_processed") / f"{sub_id}_prep.nii.gz"
            if alt_path.exists():
                return alt_path
        return file_path

    def _load_bag_uint8(self, sub_id):
        if self.memory_cache is not None and sub_id in self.memory_cache:
            return self.memory_cache[sub_id].permute(0, 2, 3, 1).numpy()

        if self.cache_dir is not None:
            cache_path = self.cache_dir / f"{sub_id}.npy"
            if cache_path.exists():
                return np.load(cache_path)

        file_path = self._resolve_nifti_path(sub_id)
        if not file_path.exists():
            if self.strict:
                raise FileNotFoundError(f"Missing preprocessed NIfTI file: {file_path}")
            return None
        if self.view_mode == "ortho":
            return extract_subject_ortho_uint8(file_path)
        return extract_subject_bag_uint8(file_path)

    def _get_bag_chw_uint8(self, sub_id):
        if self.memory_cache is not None and sub_id in self.memory_cache:
            return self.memory_cache[sub_id]
        bag_u8 = self._load_bag_uint8(sub_id)
        if bag_u8 is None:
            return None
        return torch.from_numpy(np.ascontiguousarray(bag_u8.transpose(0, 3, 1, 2)))

    def __len__(self):
        return len(self.subject_ids)

    def get_sample_label(self, idx):
        return self.labels[self.subject_ids[idx]]

    def __getitem__(self, idx):
        sub_id = self.subject_ids[idx]
        label = self.labels[sub_id]
        expected_k = 3 * len(ORTHO_FRACS) if self.view_mode == "ortho" else len(SLICE_FRACS)

        if self.raw_uint8:
            bag_t = self._get_bag_chw_uint8(sub_id)
            if bag_t is None:
                shape = (expected_k, 3, 224, 224) if self.bag_mode else (3, 224, 224)
                return torch.zeros(shape, dtype=torch.uint8), torch.tensor(label, dtype=torch.long)
            if self.bag_mode:
                return bag_t, torch.tensor(label, dtype=torch.long)
            mid_idx = np.random.randint(0, bag_t.shape[0]) if self.is_train else (bag_t.shape[0] // 2)
            return bag_t[mid_idx], torch.tensor(label, dtype=torch.long)

        bag_u8 = self._load_bag_uint8(sub_id)
        if bag_u8 is None:
            shape = (expected_k, 3, 224, 224) if self.bag_mode else (3, 224, 224)
            return torch.zeros(shape, dtype=torch.float32), torch.tensor(label, dtype=torch.long)

        if self.bag_mode:
            tensors = [self.transform(bag_u8[k]) for k in range(bag_u8.shape[0])]
            return torch.stack(tensors, dim=0), torch.tensor(label, dtype=torch.long)

        mid_idx = bag_u8.shape[0] // 2
        if self.is_train:
            mid_idx = np.random.randint(0, bag_u8.shape[0])
        return self.transform(bag_u8[mid_idx]), torch.tensor(label, dtype=torch.long)

    def get_volume_triplets(self, idx):
        sub_id = self.subject_ids[idx]
        label = self.labels[sub_id]
        if self.raw_uint8:
            bag_t = self._get_bag_chw_uint8(sub_id)
            if bag_t is None:
                return torch.zeros((1, 3, 224, 224), dtype=torch.uint8), torch.tensor(label, dtype=torch.long)
            return bag_t, torch.tensor(label, dtype=torch.long)

        bag_u8 = self._load_bag_uint8(sub_id)
        if bag_u8 is None:
            return torch.zeros((1, 3, 224, 224), dtype=torch.float32), torch.tensor(label, dtype=torch.long)

        tensors = [self.transform(bag_u8[k]) for k in range(bag_u8.shape[0])]
        return torch.stack(tensors, dim=0), torch.tensor(label, dtype=torch.long)

if __name__ == "__main__":
    splits = create_patient_level_splits()
    train_dataset = MRISliceDataset(splits["train"], splits["labels"])
    print(f"Sample dataset size: {len(train_dataset)}")
