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

def create_patient_level_splits(manifest_csv=None,
                                ppmi_dir=None,
                                summary_csv=None,
                                out_json=None,
                                data_dir=None,
                                seed=42):
    """
    Creates strict patient/subject level train/val/test splits to avoid data leakage.
    Keeps val/test balanced (50/50 PD vs HC) and uses ALL remaining valid subjects for training.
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
        for p in resolved_data_dir.glob("*_prep.nii.gz"):
            valid_subjects.add(p.name.replace("_prep.nii.gz", ""))
    elif os.path.exists(summary_csv):
        summary_df = pd.read_csv(summary_csv)
        for _, row in summary_df.iterrows():
            sub = str(row["subject_id"]).strip()
            prep_size_str = str(row["prep_size"])
            try:
                dims = [int(x.strip()) for x in prep_size_str.strip("()[]").split(",") if x.strip()]
                depth = min(dims)
                if depth >= 15:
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


class MRISliceDataset(Dataset):
    """
    PyTorch Dataset loading 2.5D MRI slices from preprocessed 3D NIfTI volumes.
    Uses multi-slice sampling during training to increase effective dataset diversity.
    """
    TRAIN_OFFSETS = [-10, -5, 0, 5, 10]

    def __init__(self, subject_ids, labels, data_dir=None, is_train=False, transform=None, strict=True, slices_per_subject=5):
        self.subject_ids = subject_ids
        self.labels = labels
        self.data_dir = Path(data_dir) if data_dir else find_nifti_processed_dir()
        self.is_train = is_train
        self.strict = strict
        self.slices_per_subject = slices_per_subject if is_train else 1

        if self.strict and len(self.subject_ids) > 0:
            missing = [s for s in self.subject_ids if not self._resolve_nifti_path(s).exists()]
            if len(missing) == len(self.subject_ids):
                raise FileNotFoundError(
                    f"No preprocessed NIfTI files (*_prep.nii.gz) found in '{self.data_dir}'. "
                    f"Pass --data-dir or set NEUROLENS_DATA_DIR to your nifti_processed folder."
                )

        if transform:
            self.transform = transform
        elif is_train:
            # Data Augmentation pipeline for Generalization
            self.transform = T.Compose([
                T.ToPILImage(),
                T.Resize((224, 224)),
                T.RandomAffine(degrees=8, translate=(0.04, 0.04), scale=(0.95, 1.05)),
                T.RandomHorizontalFlip(p=0.5),
                T.ColorJitter(brightness=0.1, contrast=0.1),
                T.ToTensor(),
                T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
            ])
        else:
            # Deterministic pipeline for Val / Test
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

    def __len__(self):
        return len(self.subject_ids) * self.slices_per_subject

    def get_sample_label(self, idx):
        sub_id = self.subject_ids[idx // self.slices_per_subject]
        return self.labels[sub_id]

    def __getitem__(self, idx):
        sub_idx = idx // self.slices_per_subject
        slice_slot = idx % self.slices_per_subject
        sub_id = self.subject_ids[sub_idx]
        label = self.labels[sub_id]
        
        file_path = self._resolve_nifti_path(sub_id)
        if not file_path.exists():
            if self.strict:
                raise FileNotFoundError(f"Missing preprocessed NIfTI file: {file_path}")
            return torch.zeros((3, 224, 224), dtype=torch.float32), torch.tensor(label, dtype=torch.long)

        img = sitk.ReadImage(str(file_path))
        arr = sitk.GetArrayFromImage(img)
        
        z_mid = arr.shape[0] // 2
        if self.is_train:
            base_off = self.TRAIN_OFFSETS[slice_slot % len(self.TRAIN_OFFSETS)]
            jitter = np.random.randint(-2, 3)
            z_mid = max(1, min(arr.shape[0] - 2, z_mid + base_off + jitter))

        slice1 = arr[max(0, z_mid - 1)]
        slice2 = arr[z_mid]
        slice3 = arr[min(arr.shape[0] - 1, z_mid + 1)]

        slice_stacked = np.stack([slice1, slice2, slice3], axis=-1)
        
        s_min, s_max = slice_stacked.min(), slice_stacked.max()
        if s_max > s_min:
            slice_uint8 = ((slice_stacked - s_min) / (s_max - s_min) * 255.0).astype(np.uint8)
        else:
            slice_uint8 = np.zeros_like(slice_stacked, dtype=np.uint8)

        img_tensor = self.transform(slice_uint8)
        return img_tensor, torch.tensor(label, dtype=torch.long)

    def get_volume_triplets(self, idx):
        sub_id = self.subject_ids[idx]
        label = self.labels[sub_id]
        
        file_path = self._resolve_nifti_path(sub_id)
        if not file_path.exists():
            if self.strict:
                raise FileNotFoundError(f"Missing preprocessed NIfTI file: {file_path}")
            return torch.zeros((1, 3, 224, 224), dtype=torch.float32), torch.tensor(label, dtype=torch.long)

        img = sitk.ReadImage(str(file_path))
        arr = sitk.GetArrayFromImage(img)
        
        z_mid = arr.shape[0] // 2
        offsets = [-6, -3, 0, 3, 6]
        triplet_tensors = []

        for off in offsets:
            z_curr = max(1, min(arr.shape[0] - 2, z_mid + off))
            s1 = arr[max(0, z_curr - 1)]
            s2 = arr[z_curr]
            s3 = arr[min(arr.shape[0] - 1, z_curr + 1)]
            stacked = np.stack([s1, s2, s3], axis=-1)
            
            s_min, s_max = stacked.min(), stacked.max()
            if s_max > s_min:
                slice_u8 = ((stacked - s_min) / (s_max - s_min) * 255.0).astype(np.uint8)
            else:
                slice_u8 = np.zeros_like(stacked, dtype=np.uint8)

            t = self.transform(slice_u8)
            triplet_tensors.append(t)

        volume_tensor = torch.stack(triplet_tensors, dim=0) # [3, 3, 224, 224]
        return volume_tensor, torch.tensor(label, dtype=torch.long)

if __name__ == "__main__":
    splits = create_patient_level_splits()
    train_dataset = MRISliceDataset(splits["train"], splits["labels"])
    print(f"Sample dataset size: {len(train_dataset)}")
