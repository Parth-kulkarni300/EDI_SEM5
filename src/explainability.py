"""
Multi-Scale, Multi-Plane Clinical Explainability (XAI) for NeuroLens AI.

Supports:
- Standalone `NeuroLensConvNeXtTiny` (single-view or 9-view ortho fallback)
- `NeuroLensBackbone` (with gated view-attention across 9 orthogonal views)
- `NeuroLensEnsemble` (with ConvNeXt-Tiny spatial saliency + per-backbone breakdown)
- Backward-compatible `ModelAgnosticGradCAM` for arbitrary CNN / ViT / Swin models

Key XAI upgrades:
1. Multi-scale Stage 3 (14x14) + Stage 4 (7x7) fusion via Grad-CAM++ / LayerCAM.
2. Strict skull-stripped brain masking (`slice > 0`) applied before normalization.
3. Always computes Parkinson's-class (`class_idx=1`) saliency, optionally paired
   with Healthy Control (`class_idx=0`) counterfactual saliency.
4. 3-plane (Axial, Coronal, Sagittal) view-attention weights and overlays.
5. Quantitative faithfulness verification: Deletion AUC, Insertion AUC,
   Top-20% saliency deletion drop vs random mask, and Brain-Mask Containment Ratio.
"""

import argparse
import json
import math
import os
import sys
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms as T
from PIL import Image

BASE_DIR = Path(__file__).resolve().parent.parent
if str(BASE_DIR) not in sys.path:
    sys.path.insert(0, str(BASE_DIR))

from src.dataset import (
    ORTHO_FRACS,
    extract_aligned_slice,
    extract_triplet_stack,
    find_nifti_processed_dir,
)
from src.model import (
    NeuroLensBackbone,
    NeuroLensConvNeXtTiny,
    NeuroLensEnsemble,
    NeuroLensMC3_18,
    build_model,
    load_ensemble_checkpoint,
)

PLANE_NAMES: Tuple[str, ...] = ("axial", "coronal", "sagittal")
PLANE_LABELS: Dict[str, str] = {
    "axial": "Axial",
    "coronal": "Coronal",
    "sagittal": "Sagittal",
}
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
KINETICS_MEAN = (0.43216, 0.394666, 0.37645)
KINETICS_STD = (0.22803, 0.22145, 0.216989)

EVAL_TRANSFORM = T.Compose(
    [
        T.ToPILImage(),
        T.Resize((224, 224)),
        T.ToTensor(),
        T.Normalize(mean=list(IMAGENET_MEAN), std=list(IMAGENET_STD)),
    ]
)


# ─────────────────────────────────────────────────────────────────────────────
# Backward-compatible Model-Agnostic Grad-CAM utilities
# ─────────────────────────────────────────────────────────────────────────────
def _is_vit_model(model: nn.Module) -> bool:
    name = model.__class__.__name__.lower()
    if "vit" in name:
        return True
    backbone = getattr(model, "backbone", None)
    return backbone is not None and "visiontransformer" in backbone.__class__.__name__.lower()


def _is_swin_model(model: nn.Module) -> bool:
    name = model.__class__.__name__.lower()
    if "swin" in name:
        return True
    backbone = getattr(model, "backbone", None)
    return backbone is not None and "swintransformer" in backbone.__class__.__name__.lower()


def find_target_layer(model: nn.Module) -> nn.Module:
    """
    Resolve the best spatial/token layer for Grad-CAM without hardcoding
    architecture-specific attribute paths.
    """
    if hasattr(model, "get_target_layer") and callable(model.get_target_layer):
        layer = model.get_target_layer()
        if layer is not None:
            return layer
    if hasattr(model, "get_gradcam_target_layer") and callable(model.get_gradcam_target_layer):
        layer = model.get_gradcam_target_layer()
        if layer is not None:
            return layer

    backbone = getattr(model, "backbone", model)

    if _is_swin_model(model):
        if hasattr(backbone, "norm") and isinstance(backbone.norm, nn.Module):
            return backbone.norm
        if hasattr(backbone, "features") and len(backbone.features) > 0:
            return backbone.features[-1]

    if _is_vit_model(model):
        encoder = getattr(backbone, "encoder", None)
        layers = getattr(encoder, "layers", None) if encoder is not None else None
        if layers is not None and len(layers) > 0:
            last_block = layers[-1]
            return getattr(last_block, "ln_1", last_block)

    last_conv: Optional[nn.Module] = None
    for module in model.modules():
        if isinstance(module, (nn.Conv2d, nn.Conv3d)):
            last_conv = module

    if last_conv is not None:
        return last_conv

    raise ValueError(
        f"Could not auto-detect a convolutional or transformer target layer in {model.__class__.__name__}. "
        "Pass `target_layer` explicitly or implement `get_target_layer()` on the model."
    )


def _to_bchw(tensor: torch.Tensor, is_swin: bool = False) -> torch.Tensor:
    """Normalize activations/gradients into [B, C, H, W] (or [B, C, D, H, W] for 3D CNNs)."""
    if tensor.ndim == 5:
        return tensor
    if tensor.ndim == 4:
        if is_swin:
            return tensor.permute(0, 3, 1, 2).contiguous()
        return tensor
    if tensor.ndim == 3:
        b, n, c = tensor.shape
        side = int(math.isqrt(n))
        if side * side == n:
            tokens = tensor
        else:
            tokens = tensor[:, 1:, :]
            n_patches = tokens.shape[1]
            side = int(math.isqrt(n_patches))
            if side * side != n_patches:
                raise ValueError(f"Cannot reshape {n_patches} transformer tokens into a square 2D grid.")
        return tokens.reshape(b, side, side, c).permute(0, 3, 1, 2).contiguous()
    raise ValueError(f"Unsupported activation tensor rank {tensor.ndim} for Grad-CAM.")


class ModelAgnosticGradCAM:
    """Architecture-independent Grad-CAM generator for PyTorch classification models."""

    def __init__(self, model: nn.Module, target_layer: Optional[nn.Module] = None):
        self.model = model
        self.target_layer = target_layer if target_layer is not None else find_target_layer(model)
        self._is_swin = _is_swin_model(model)

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_size: Tuple[int, int],
        class_idx: Optional[int] = 1,
        slice_frac: float = 0.5,
        brain_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        activations: Dict[str, torch.Tensor] = {}
        gradients: Dict[str, torch.Tensor] = {}

        def _forward_hook(_module, _inp, out):
            activations["val"] = out.detach()
            if out.requires_grad:
                out.register_hook(lambda grad: gradients.__setitem__("val", grad.detach()))

        hook_fwd = self.target_layer.register_forward_hook(_forward_hook)
        try:
            self.model.eval()
            x = input_tensor.clone().requires_grad_(True)
            outputs = self.model(x)
            probs = torch.softmax(outputs, dim=1).squeeze(0).detach().cpu().numpy()

            target_cls = int(np.argmax(probs)) if class_idx is None else int(class_idx)
            self.model.zero_grad()
            outputs[0, target_cls].backward()

            if "val" not in activations or "val" not in gradients:
                raise RuntimeError("Grad-CAM hooks did not capture activations/gradients from target layer.")

            act = _to_bchw(activations["val"], is_swin=self._is_swin)
            grad = _to_bchw(gradients["val"], is_swin=self._is_swin)
            spatial_dims = tuple(range(2, grad.ndim))
            weights = grad.mean(dim=spatial_dims, keepdim=True)
            cam = F.relu((weights * act).sum(dim=1, keepdim=True))

            if cam.ndim == 5:
                depth = cam.shape[2]
                z_idx = max(0, min(depth - 1, int(round(slice_frac * (depth - 1)))))
                cam = cam[:, :, z_idx, :, :]

            cam_up = F.interpolate(cam, size=target_size, mode="bilinear", align_corners=False)
            cam_norm, _ = apply_brain_mask_and_normalize(cam_up.squeeze().cpu().numpy(), brain_mask=brain_mask)
            return cam_norm, probs
        finally:
            hook_fwd.remove()


# ─────────────────────────────────────────────────────────────────────────────
# Masking, Normalization, and Multi-Scale ConvNeXt-Tiny CAM
# ─────────────────────────────────────────────────────────────────────────────
def _resize_mask(mask: np.ndarray, target_size: Tuple[int, int]) -> np.ndarray:
    mask_bool = np.asarray(mask) > 0
    if mask_bool.shape == tuple(target_size):
        return mask_bool
    pil_m = Image.fromarray((mask_bool.astype(np.uint8) * 255))
    resized = pil_m.resize((target_size[1], target_size[0]), Image.NEAREST)
    return np.asarray(resized) > 0


def apply_brain_mask_and_normalize(
    cam_2d: np.ndarray,
    brain_mask: Optional[np.ndarray] = None,
) -> Tuple[np.ndarray, float]:
    """
    Compute pre-mask brain containment ratio, zero out non-brain pixels,
    and min-max normalize strictly inside the skull-stripped brain mask.
    """
    cam_np = np.maximum(np.asarray(cam_2d, dtype=np.float32), 0.0)

    if brain_mask is None:
        cmin, cmax = float(cam_np.min()), float(cam_np.max())
        if cmax > cmin + 1e-12:
            norm = (cam_np - cmin) / (cmax - cmin + 1e-8)
        else:
            norm = np.zeros_like(cam_np, dtype=np.float32)
        return norm.astype(np.float32), 1.0

    if cam_np.ndim == 2:
        h, w = cam_np.shape
        mask = _resize_mask(brain_mask, (h, w))
    else:
        mask_arr = np.asarray(brain_mask, dtype=bool)
        if mask_arr.shape != cam_np.shape:
            mask_t = torch.from_numpy(mask_arr.astype(np.float32)).unsqueeze(0).unsqueeze(0)
            mask = F.interpolate(mask_t, size=cam_np.shape, mode="nearest").squeeze().numpy() > 0.5
        else:
            mask = mask_arr
    total_energy = float(cam_np.sum())
    if not np.any(mask):
        return np.zeros_like(cam_np, dtype=np.float32), 0.0

    inside_energy = float(cam_np[mask].sum())
    containment_ratio = (inside_energy / (total_energy + 1e-8)) if total_energy > 1e-12 else 0.0
    containment_ratio = float(np.clip(containment_ratio, 0.0, 1.0))

    masked = np.where(mask, cam_np, 0.0).astype(np.float32)
    vals = masked[mask]
    vmin, vmax = float(vals.min()), float(vals.max())
    if vmax > vmin + 1e-12:
        norm = np.zeros_like(masked, dtype=np.float32)
        norm[mask] = (vals - vmin) / (vmax - vmin + 1e-8)
    else:
        norm = np.zeros_like(masked, dtype=np.float32)
    return norm, containment_ratio


def _compute_cam_from_act_grad(
    act: torch.Tensor,
    grad: torch.Tensor,
    method: str = "gradcam++",
) -> torch.Tensor:
    """
    Compute per-sample 2D CAM [N, 1, H, W] from [N, C, H, W] activations & gradients.
    """
    method_l = method.lower()
    if method_l == "layercam":
        weights = F.relu(grad)
        return F.relu((weights * act).sum(dim=1, keepdim=True))

    if method_l == "gradcam++":
        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)
        sum_act = act.sum(dim=(2, 3), keepdim=True)
        denom = 2.0 * grad_2 + sum_act * grad_3
        denom = torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom))
        alpha = grad_2 / denom
        alpha = torch.where(grad != 0.0, alpha, torch.zeros_like(alpha))
        weights = (alpha * F.relu(grad)).sum(dim=(2, 3), keepdim=True)
        return F.relu((weights * act).sum(dim=1, keepdim=True))

    # Standard Grad-CAM fallback
    weights = grad.mean(dim=(2, 3), keepdim=True)
    return F.relu((weights * act).sum(dim=1, keepdim=True))


def resolve_convnext_model(
    model: nn.Module,
) -> Tuple[nn.Module, bool, Optional[NeuroLensEnsemble]]:
    """
    Resolve the underlying ConvNeXt-Tiny module from:
    - NeuroLensConvNeXtTiny
    - NeuroLensBackbone(arch='convnext_tiny')
    - NeuroLensEnsemble (containing 'convnext_tiny')
    """
    if isinstance(model, NeuroLensEnsemble):
        if "convnext_tiny" not in model.models:
            raise ValueError(f"NeuroLensEnsemble does not contain 'convnext_tiny' (has {model.archs}).")
        return model.models["convnext_tiny"], True, model

    if isinstance(model, (NeuroLensConvNeXtTiny, NeuroLensBackbone)):
        if getattr(model, "arch", "convnext_tiny") != "convnext_tiny":
            raise ValueError(f"Expected convnext_tiny architecture, got '{getattr(model, 'arch', None)}'.")
        return model, False, None

    backbone = getattr(model, "backbone", None)
    if backbone is not None and hasattr(backbone, "features") and len(backbone.features) >= 8:
        return model, False, None

    raise ValueError(f"Unsupported model type for ConvNeXtMultiScaleCAM: {model.__class__.__name__}")


class ConvNeXtMultiScaleCAM:
    """
    Multi-scale saliency generator fusing ConvNeXt-Tiny Stage 3 (14x14, features[5])
    and Stage 4 (7x7, features[7]) via Grad-CAM++, LayerCAM, or Hybrid (LayerCAM@S3 + Grad-CAM++@S4).
    """

    def __init__(
        self,
        model: nn.Module,
        method: str = "gradcam++",
        stage_weights: Tuple[float, float] = (0.45, 0.55),
    ):
        valid_methods = ("gradcam++", "layercam", "hybrid", "gradcam")
        if method.lower() not in valid_methods:
            raise ValueError(f"Unsupported method '{method}'. Choose from {valid_methods}.")

        self.model = model
        self.convnext_model, self.is_ensemble, self.ensemble_model = resolve_convnext_model(model)
        self.method = method.lower()
        w3, w4 = float(stage_weights[0]), float(stage_weights[1])
        w_sum = max(1e-8, w3 + w4)
        self.stage_weights = (w3 / w_sum, w4 / w_sum)

        features = self.convnext_model.backbone.features
        self.stage3_layer = features[5]  # [N, 384, 14, 14]
        self.stage4_layer = features[7]  # [N, 768, 7, 7]

    def _run_pass(
        self,
        input_tensor: torch.Tensor,
        class_idx: int,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, np.ndarray, Optional[np.ndarray]]:
        acts: Dict[str, torch.Tensor] = {}
        grads: Dict[str, torch.Tensor] = {}

        def _make_hook(key: str):
            def _fwd_hook(_module, _inp, out):
                acts[key] = out.detach()
                if out.requires_grad:
                    out.register_hook(lambda g: grads.__setitem__(key, g.detach()))

            return _fwd_hook

        h3 = self.stage3_layer.register_forward_hook(_make_hook("s3"))
        h4 = self.stage4_layer.register_forward_hook(_make_hook("s4"))

        try:
            self.model.eval()
            x = input_tensor.detach().clone().requires_grad_(True)
            view_weights_np: Optional[np.ndarray] = None

            if self.is_ensemble:
                probs_t = self.ensemble_model.predict_probs(x, use_tta=False).clamp(1e-6, 1.0 - 1e-6)
                scores = torch.log(probs_t)
                probs_np = probs_t.squeeze(0).detach().cpu().numpy()
                if x.ndim == 5 and getattr(self.convnext_model, "use_view_attention", False):
                    with torch.no_grad():
                        _, vw = self.convnext_model.forward_bag(x.detach(), return_weights=True)
                        view_weights_np = vw.squeeze(0).cpu().numpy()
            elif x.ndim == 5 and isinstance(self.convnext_model, NeuroLensBackbone):
                scores, vw = self.convnext_model.forward_bag(x, return_weights=True)
                probs_np = torch.softmax(scores.float(), dim=1).squeeze(0).detach().cpu().numpy()
                view_weights_np = vw.squeeze(0).detach().cpu().numpy()
            else:
                scores = self.convnext_model(x)
                probs_t = torch.softmax(scores.float(), dim=1)
                probs_np = probs_t.detach().cpu().numpy()
                if probs_np.shape[0] == 1:
                    probs_np = probs_np[0]

            self.model.zero_grad(set_to_none=True)
            if scores.shape[0] == 1:
                scores[0, int(class_idx)].backward()
            else:
                scores[:, int(class_idx)].sum().backward()

            if "s3" not in grads or "s4" not in grads:
                raise RuntimeError("Failed to capture Stage 3 / Stage 4 gradients from ConvNeXt-Tiny.")

            return acts["s3"], grads["s3"], acts["s4"], grads["s4"], probs_np, view_weights_np
        finally:
            h3.remove()
            h4.remove()

    def generate_batch(
        self,
        input_tensor: torch.Tensor,
        target_size: Tuple[int, int] = (224, 224),
        class_idx: int = 1,
        brain_masks: Optional[Sequence[Optional[np.ndarray]]] = None,
    ) -> Tuple[List[np.ndarray], List[float], np.ndarray, Optional[np.ndarray]]:
        """
        Compute multi-scale Stage 3 + Stage 4 CAMs for every slice in a 4D [N, 3, H, W]
        or 5D [1, K, 3, H, W] input tensor.
        """
        act3, grad3, act4, grad4, probs_np, view_weights_np = self._run_pass(input_tensor, class_idx=class_idx)

        m3 = "layercam" if self.method == "hybrid" else self.method
        m4 = "gradcam++" if self.method == "hybrid" else self.method
        cam3 = _compute_cam_from_act_grad(act3, grad3, method=m3)  # [N, 1, 14, 14]
        cam4 = _compute_cam_from_act_grad(act4, grad4, method=m4)  # [N, 1, 7, 7]

        cam3_up = F.interpolate(cam3, size=target_size, mode="bilinear", align_corners=False)
        cam4_up = F.interpolate(cam4, size=target_size, mode="bilinear", align_corners=False)

        n_maps = cam4_up.shape[0]
        w3, w4 = self.stage_weights
        cams_out: List[np.ndarray] = []
        containments: List[float] = []

        for idx in range(n_maps):
            c3 = cam3_up[idx, 0].cpu().numpy()
            c4 = cam4_up[idx, 0].cpu().numpy()
            if float(c3.max()) > 1e-12:
                c3 = c3 / (float(c3.max()) + 1e-8)
            if float(c4.max()) > 1e-12:
                c4 = c4 / (float(c4.max()) + 1e-8)

            fused_raw = (w3 * c3 + w4 * c4).astype(np.float32)
            mask_i = brain_masks[idx] if (brain_masks is not None and idx < len(brain_masks)) else None
            cam_norm, containment = apply_brain_mask_and_normalize(fused_raw, brain_mask=mask_i)
            cams_out.append(cam_norm)
            containments.append(containment)

        return cams_out, containments, probs_np, view_weights_np

    def generate(
        self,
        input_tensor: torch.Tensor,
        target_size: Tuple[int, int] = (224, 224),
        class_idx: int = 1,
        brain_mask: Optional[np.ndarray] = None,
    ) -> Tuple[np.ndarray, np.ndarray]:
        """Single-map convenience API compatible with ModelAgnosticGradCAM.generate."""
        cams, _, probs_np, _ = self.generate_batch(
            input_tensor=input_tensor,
            target_size=target_size,
            class_idx=class_idx,
            brain_masks=[brain_mask] if brain_mask is not None else None,
        )
        return cams[0], probs_np


# ─────────────────────────────────────────────────────────────────────────────
# 3D Volume -> 9-View Ortho Bag Extraction with Slice Metadata
# ─────────────────────────────────────────────────────────────────────────────
def extract_ortho_bag_with_metadata(
    arr: np.ndarray,
    fracs: Tuple[float, ...] = ORTHO_FRACS,
    out_size: int = 224,
    override_axial_slice: Optional[int] = None,
) -> Tuple[np.ndarray, List[Dict[str, Any]]]:
    """
    Extract the 9-view orthogonal 2.5D triplets (Axial, Coronal, Sagittal) from a 3D RAS volume
    matching `src.dataset.extract_subject_ortho_uint8`, along with per-view metadata,
    original-resolution normalized slices, and binary brain masks (`slice > 0`).
    """
    stacks: List[np.ndarray] = []
    views_meta: List[Dict[str, Any]] = []
    view_idx = 0

    for axis, plane in zip((0, 1, 2), PLANE_NAMES):
        depth = arr.shape[axis]
        step = max(1, depth // 40)
        for frac_pos, frac in enumerate(fracs):
            is_overridden = False
            if plane == "axial" and override_axial_slice is not None and frac_pos == len(fracs) // 2:
                center = max(0, min(depth - 1, int(override_axial_slice)))
                is_overridden = True
            else:
                center = int(round(frac * (depth - 1)))

            triplet_u8 = extract_triplet_stack(arr, center, slice_axis=axis, step=step)
            if triplet_u8.shape[0] != out_size or triplet_u8.shape[1] != out_size:
                triplet_u8 = np.array(Image.fromarray(triplet_u8).resize((out_size, out_size), Image.BILINEAR))
            stacks.append(triplet_u8)

            norm_slice = extract_aligned_slice(arr, center, slice_axis=axis)
            brain_mask_orig = norm_slice > 0
            brain_mask_224 = (triplet_u8[:, :, 1] > 0) | _resize_mask(brain_mask_orig, (out_size, out_size))

            views_meta.append(
                {
                    "view_idx": view_idx,
                    "plane": plane,
                    "plane_label": PLANE_LABELS[plane],
                    "axis": axis,
                    "frac": float(frac),
                    "slice_idx": int(center),
                    "total_slices": int(depth),
                    "norm_slice": norm_slice,
                    "brain_mask_orig": brain_mask_orig,
                    "brain_mask_224": brain_mask_224,
                    "is_overridden": is_overridden,
                }
            )
            view_idx += 1

    return np.stack(stacks, axis=0), views_meta


def _bag_uint8_to_tensor(bag_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    tensors = [EVAL_TRANSFORM(bag_u8[k]) for k in range(bag_u8.shape[0])]
    return torch.stack(tensors, dim=0).to(device)


# ─────────────────────────────────────────────────────────────────────────────
# Faithfulness Verification (Deletion / Insertion AUC & Top-k% Drop)
# ─────────────────────────────────────────────────────────────────────────────
def _predict_pd_probs_batched(
    model: nn.Module,
    batch_inputs: torch.Tensor,
    chunk_size: int = 8,
) -> np.ndarray:
    """Evaluate P(PD) across perturbed inputs (4D [N,3,H,W] or 5D [N,K,3,H,W]) in memory-safe chunks."""
    model.eval()
    probs_out: List[float] = []
    with torch.no_grad():
        for start in range(0, batch_inputs.shape[0], chunk_size):
            sub = batch_inputs[start : start + chunk_size]
            if isinstance(model, NeuroLensEnsemble):
                p = model.predict_probs(sub, use_tta=False)[:, 1]
            else:
                logits = model(sub)
                p = torch.softmax(logits.float(), dim=1)[:, 1]
            probs_out.extend(p.detach().cpu().tolist())
    return np.asarray(probs_out, dtype=np.float32)


def _predict_pd_probs_perturbed_bag(
    model: nn.Module,
    orig_bag: torch.Tensor,
    perturbed_views: torch.Tensor,
    target_v: int,
    chunk_size: int = 8,
) -> np.ndarray:
    """
    Fast exact P(PD) evaluation when only view `target_v` in a 5D bag [1, K, 3, H, W]
    is perturbed: caches features for the K-1 unchanged views instead of recomputing K*N passes.
    """
    model.eval()
    n_pert = perturbed_views.shape[0]
    k_views = orig_bag.shape[1]

    def _eval_backbone(bb: NeuroLensBackbone) -> torch.Tensor:
        with torch.no_grad():
            orig_flat = orig_bag.view(k_views, *orig_bag.shape[2:])
            orig_feats = bb.extract_features(orig_flat)  # [K, D]
            pert_feats_list = []
            for start in range(0, n_pert, chunk_size):
                sub = perturbed_views[start : start + chunk_size]
                pert_feats_list.append(bb.extract_features(sub))
            pert_feats = torch.cat(pert_feats_list, dim=0)  # [N, D]

            bag_feats = orig_feats.unsqueeze(0).expand(n_pert, -1, -1).clone()
            bag_feats[:, target_v, :] = pert_feats

            if bb.view_attn is not None:
                attn_w = torch.softmax(bb.view_attn(bag_feats), dim=1)
                pooled = (attn_w * bag_feats).sum(dim=1)
            else:
                pooled = bag_feats.mean(dim=1)
            logits = bb.head(pooled)
            return torch.softmax(logits.float(), dim=1)

    if isinstance(model, NeuroLensEnsemble):
        probs_sum = None
        for idx_a, arch in enumerate(model.archs):
            p_arch = _eval_backbone(model.models[arch])
            w = model.model_weights[idx_a]
            probs_sum = w * p_arch if probs_sum is None else (probs_sum + w * p_arch)
        return probs_sum[:, 1].detach().cpu().numpy()

    if isinstance(model, NeuroLensBackbone):
        return _eval_backbone(model)[:, 1].detach().cpu().numpy()

    # Generic fallback for any custom 5D model
    bag_batch = orig_bag.expand(n_pert, -1, -1, -1, -1).clone()
    bag_batch[:, target_v] = perturbed_views
    return _predict_pd_probs_batched(model, bag_batch, chunk_size=chunk_size)


def compute_faithfulness_metrics(
    model: nn.Module,
    input_tensor: torch.Tensor,
    cam_224: np.ndarray,
    brain_mask_224: Optional[np.ndarray] = None,
    view_idx: Optional[int] = None,
    steps: int = 6,
    seed: int = 42,
) -> Dict[str, Any]:
    """
    Lightweight XAI faithfulness check on the most salient view:
    - Deletion AUC: drop in P(PD) as top salient brain pixels are replaced with MRI zero-intensity baseline.
    - Insertion AUC: rise in P(PD) as top salient brain pixels are revealed onto MRI zero-intensity baseline.
    - Top-20% Deletion Drop vs Random-20% Brain Mask Drop (`faithfulness_delta`).
    """
    device = input_tensor.device
    mean_t = torch.tensor(IMAGENET_MEAN, device=device, dtype=torch.float32).view(3, 1, 1)
    std_t = torch.tensor(IMAGENET_STD, device=device, dtype=torch.float32).view(3, 1, 1)
    baseline_pixel = (0.0 - mean_t) / std_t  # True MRI background intensity (0.0) in normalized space

    is_bag = input_tensor.ndim == 5
    if is_bag:
        target_v = 0 if view_idx is None else int(view_idx)
        base_img = input_tensor[0, target_v]  # [3, 224, 224]
    else:
        target_v = 0
        base_img = input_tensor[0] if input_tensor.shape[0] == 1 else input_tensor[target_v]

    h, w = base_img.shape[-2], base_img.shape[-1]
    cam_rs = np.asarray(cam_224, dtype=np.float32)
    if cam_rs.shape != (h, w):
        cam_rs = np.array(Image.fromarray(cam_rs).resize((w, h), Image.BILINEAR), dtype=np.float32)

    if brain_mask_224 is not None:
        mask_bool = _resize_mask(brain_mask_224, (h, w))
        candidate_indices = np.flatnonzero(mask_bool.reshape(-1))
        if candidate_indices.size == 0:
            candidate_indices = np.arange(h * w)
    else:
        candidate_indices = np.arange(h * w)

    flat_cam = cam_rs.reshape(-1)
    order_local = np.argsort(-flat_cam[candidate_indices], kind="mergesort")
    ranked_pixels = candidate_indices[order_local]
    n_cand = len(ranked_pixels)

    fracs = np.linspace(0.0, 1.0, steps)
    del_imgs: List[torch.Tensor] = []
    ins_imgs: List[torch.Tensor] = []
    baseline_img = baseline_pixel.expand_as(base_img)

    for frac in fracs:
        k_top = int(round(frac * n_cand))
        keep_mask = torch.zeros(h * w, device=device, dtype=torch.bool)
        if k_top > 0:
            top_idx = torch.from_numpy(ranked_pixels[:k_top]).to(device=device, dtype=torch.long)
            keep_mask[top_idx] = True
        keep_mask_2d = keep_mask.view(1, h, w)

        del_imgs.append(torch.where(keep_mask_2d, baseline_img, base_img))
        ins_imgs.append(torch.where(keep_mask_2d, base_img, baseline_img))

    # Random-20% baseline comparison
    rng = np.random.RandomState(seed)
    k_20 = max(1, int(round(0.20 * n_cand)))
    rand_idx = torch.from_numpy(rng.choice(candidate_indices, size=k_20, replace=False)).to(device=device, dtype=torch.long)
    rand_mask = torch.zeros(h * w, device=device, dtype=torch.bool)
    rand_mask[rand_idx] = True
    rand_img = torch.where(rand_mask.view(1, h, w), baseline_img, base_img)

    all_views = torch.stack(del_imgs + ins_imgs + [rand_img], dim=0)  # [2*steps + 1, 3, H, W]
    if is_bag:
        probs = _predict_pd_probs_perturbed_bag(model, input_tensor, all_views, target_v=target_v, chunk_size=8)
    else:
        probs = _predict_pd_probs_batched(model, all_views, chunk_size=8)
    del_probs = probs[:steps]
    ins_probs = probs[steps : 2 * steps]
    rand20_prob = float(probs[-1])

    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    deletion_auc = float(trapz_fn(del_probs, fracs))
    insertion_auc = float(trapz_fn(ins_probs, fracs))

    idx_20 = int(np.argmin(np.abs(fracs - 0.20)))
    orig_prob = float(del_probs[0])
    top20_prob = float(del_probs[idx_20])
    top20_drop = float(orig_prob - top20_prob)
    random20_drop = float(orig_prob - rand20_prob)

    return {
        "deletion_auc": round(deletion_auc, 4),
        "insertion_auc": round(insertion_auc, 4),
        "orig_pd_prob": round(orig_prob, 4),
        "top20_deletion_drop": round(top20_drop, 4),
        "random20_deletion_drop": round(random20_drop, 4),
        "faithfulness_delta": round(top20_drop - random20_drop, 4),
        "deletion_curve": [round(float(v), 4) for v in del_probs],
        "insertion_curve": [round(float(v), 4) for v in ins_probs],
        "curve_fractions": [round(float(v), 2) for v in fracs],
    }


# ─────────────────────────────────────────────────────────────────────────────
# End-to-End Multi-Plane Subject Explanation Pipeline
# ─────────────────────────────────────────────────────────────────────────────
def _select_best_plane_view(
    views_meta: List[Dict[str, Any]],
    view_weights: np.ndarray,
    plane: str,
) -> int:
    candidates = [m["view_idx"] for m in views_meta if m["plane"] == plane]
    for idx in candidates:
        if views_meta[idx].get("is_overridden", False):
            return idx
    # Tie-breaker favors the central (0.50) slice
    center_idx = candidates[len(candidates) // 2]
    best_idx = max(candidates, key=lambda idx: (round(float(view_weights[idx]), 6), idx == center_idx))
    return int(best_idx)


def volume_to_mc3_tensor(
    arr: np.ndarray,
    target_shape: Tuple[int, int, int] = (64, 128, 128),
    device: torch.device = torch.device("cpu"),
) -> torch.Tensor:
    """
    Normalize a 3D brain MRI volume [Z, Y, X] and resample to [1, 3, D, H, W]
    for 3D MC3-18 inference with Kinetics-400 channel normalization.
    """
    mask = arr > 0
    norm = np.zeros_like(arr, dtype=np.float32)
    if np.any(mask):
        p1, p99 = np.percentile(arr[mask], (1, 99))
        clipped = np.clip((arr - p1) / (p99 - p1 + 1e-8), 0.0, 1.0)
        norm[mask] = clipped[mask]

    vol_t = torch.from_numpy(norm).to(device=device, dtype=torch.float32).unsqueeze(0).unsqueeze(0)
    vol_res = F.interpolate(vol_t, size=target_shape, mode="trilinear", align_corners=False)
    x = vol_res.repeat(1, 3, 1, 1, 1)
    mean = torch.tensor(KINETICS_MEAN, device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    std = torch.tensor(KINETICS_STD, device=device, dtype=torch.float32).view(1, 3, 1, 1, 1)
    return (x - mean) / std


def compute_cam_3d(
    act: torch.Tensor,
    grad: torch.Tensor,
    method: str = "gradcam++",
) -> torch.Tensor:
    """Compute 3D CAM [1, 1, D, H, W] from 5D [1, C, D, H, W] activations & gradients."""
    method_l = method.lower()
    if method_l == "layercam":
        return F.relu((F.relu(grad) * act).sum(dim=1, keepdim=True))

    if method_l == "gradcam++":
        grad_2 = grad.pow(2)
        grad_3 = grad.pow(3)
        sum_act = act.sum(dim=(2, 3, 4), keepdim=True)
        denom = 2.0 * grad_2 + sum_act * grad_3
        denom = torch.where(denom.abs() > 1e-12, denom, torch.ones_like(denom))
        alpha = grad_2 / denom
        alpha = torch.where(grad != 0.0, alpha, torch.zeros_like(alpha))
        weights = (alpha * F.relu(grad)).sum(dim=(2, 3, 4), keepdim=True)
        return F.relu((weights * act).sum(dim=1, keepdim=True))

    weights = grad.mean(dim=(2, 3, 4), keepdim=True)
    return F.relu((weights * act).sum(dim=1, keepdim=True))


def explain_mri_volume_3d(
    model: nn.Module,
    arr: np.ndarray,
    device: torch.device = torch.device("cpu"),
    target_slice: Optional[int] = None,
    threshold: Optional[float] = None,
    method: str = "gradcam++",
    include_counterfactual: bool = True,
    run_faithfulness: bool = True,
) -> Dict[str, Any]:
    """
    Run true 3D volumetric inference + 3D Layer4 Grad-CAM++ XAI on MC3-18 [Z, Y, X].
    """
    mc3_shape = (64, 128, 128)
    x_in = volume_to_mc3_tensor(arr, target_shape=mc3_shape, device=device)
    target_layer = model.get_gradcam_target_layer()

    def _run_cam_class(cls_idx: int) -> Tuple[np.ndarray, np.ndarray]:
        acts: Dict[str, torch.Tensor] = {}
        grads: Dict[str, torch.Tensor] = {}

        def _fwd(_m, _i, out):
            acts["v"] = out.detach()
            if out.requires_grad:
                out.register_hook(lambda g: grads.__setitem__("v", g.detach()))

        hook = target_layer.register_forward_hook(_fwd)
        try:
            model.eval()
            x = x_in.clone().requires_grad_(True)
            logits = model(x)
            probs_arr = torch.softmax(logits.float(), dim=1).squeeze(0).detach().cpu().numpy()
            model.zero_grad(set_to_none=True)
            logits[0, cls_idx].backward()
            cam_small = compute_cam_3d(acts["v"], grads["v"], method=method)
            # Keep 3D CAM at mc3_shape (64x128x128) to avoid allocating huge full-volume tensors on CPU
            cam_vol_t = F.interpolate(cam_small, size=mc3_shape, mode="trilinear", align_corners=False)
            cam_vol = cam_vol_t.squeeze().detach().cpu().numpy().astype(np.float32)
            return cam_vol, probs_arr
        finally:
            hook.remove()

    cam_pd_raw, probs_arr = _run_cam_class(1)
    prob_hc, prob_pd = float(probs_arr[0]), float(probs_arr[1])

    cam_hc_raw: Optional[np.ndarray] = None
    if include_counterfactual:
        cam_hc_raw, _ = _run_cam_class(0)

    mask_3d_t = F.interpolate(
        torch.from_numpy((arr > 0).astype(np.float32)).unsqueeze(0).unsqueeze(0),
        size=mc3_shape,
        mode="nearest",
    ).squeeze().numpy() > 0.5

    cam_pd_3d, containment_3d = apply_brain_mask_and_normalize(cam_pd_raw, brain_mask=mask_3d_t)
    cam_hc_3d = None
    if cam_hc_raw is not None:
        cam_hc_3d, _ = apply_brain_mask_and_normalize(cam_hc_raw, brain_mask=mask_3d_t)

    # Locate true 3D Grad-CAM++ peak in mc3_shape and map to original [Z, Y, X] indices
    nz, ny, nx = arr.shape
    mz, my, mx = mc3_shape
    p_mz, p_my, p_mx = np.unravel_index(int(np.argmax(cam_pd_3d)), cam_pd_3d.shape)
    peak_z = int(round(p_mz * (nz - 1) / max(1, mz - 1)))
    peak_y = int(round(p_my * (ny - 1) / max(1, my - 1)))
    peak_x = int(round(p_mx * (nx - 1) / max(1, mx - 1)))

    hotspot_3d = (
        round(((p_mx + 0.5) / mx - 0.5) * 1.4, 3),
        round(((p_mz + 0.5) / mz - 0.5) * 1.1 - 0.12, 3),
        round(((p_my + 0.5) / my - 0.5) * 1.6, 3),
    )

    # Extract Axial (axis=0), Coronal (axis=1), Sagittal (axis=2) slices
    slice_indices = {
        "axial": int(max(0, min(nz - 1, target_slice if target_slice is not None else peak_z))),
        "coronal": int(max(0, min(ny - 1, peak_y))),
        "sagittal": int(max(0, min(nx - 1, peak_x))),
    }
    mc3_slice_indices = {
        "axial": int(round(slice_indices["axial"] * (mz - 1) / max(1, nz - 1))),
        "coronal": int(round(slice_indices["coronal"] * (my - 1) / max(1, ny - 1))),
        "sagittal": int(round(slice_indices["sagittal"] * (mx - 1) / max(1, nx - 1))),
    }
    axis_map = {"axial": 0, "coronal": 1, "sagittal": 2}

    plane_energies: Dict[str, float] = {}
    planes_out: Dict[str, Dict[str, Any]] = {}
    for plane in PLANE_NAMES:
        ax = axis_map[plane]
        s_idx = slice_indices[plane]
        m_idx = mc3_slice_indices[plane]
        ns = extract_aligned_slice(arr, s_idx, slice_axis=ax)
        if ax == 0:
            c_pd_small = np.flipud(cam_pd_3d[m_idx, :, :])
            c_hc_small = np.flipud(cam_hc_3d[m_idx, :, :]) if cam_hc_3d is not None else None
        elif ax == 1:
            c_pd_small = np.flipud(cam_pd_3d[:, m_idx, :])
            c_hc_small = np.flipud(cam_hc_3d[:, m_idx, :]) if cam_hc_3d is not None else None
        else:
            c_pd_small = np.flipud(cam_pd_3d[:, :, m_idx])
            c_hc_small = np.flipud(cam_hc_3d[:, :, m_idx]) if cam_hc_3d is not None else None

        h_orig, w_orig = ns.shape
        c_pd_2d = np.array(Image.fromarray(c_pd_small).resize((w_orig, h_orig), Image.BILINEAR), dtype=np.float32)
        c_hc_2d = (
            np.array(Image.fromarray(c_hc_small).resize((w_orig, h_orig), Image.BILINEAR), dtype=np.float32)
            if c_hc_small is not None
            else None
        )

        mask_2d = ns > 0.05
        c_pd_norm, contain_2d = apply_brain_mask_and_normalize(c_pd_2d, brain_mask=mask_2d)
        c_hc_norm = None
        c_contrast_norm = None
        if c_hc_2d is not None:
            c_hc_norm, _ = apply_brain_mask_and_normalize(c_hc_2d, brain_mask=mask_2d)
            c_contrast_norm, _ = apply_brain_mask_and_normalize(np.maximum(c_pd_norm - c_hc_norm, 0.0), brain_mask=mask_2d)

        plane_energies[plane] = float(c_pd_2d.mean()) + 1e-4
        total_sl = arr.shape[ax]
        planes_out[plane] = {
            "view_idx": ax,
            "plane": plane,
            "plane_label": PLANE_LABELS[plane],
            "slice_idx": s_idx,
            "total_slices": total_sl,
            "frac": round(s_idx / max(1, total_sl - 1), 3),
            "weight_pct": 0.0,
            "view_weight_pct": 0.0,
            "containment_ratio": round(contain_2d, 4),
            "containment_pct": round(contain_2d * 100.0, 1),
            "norm_slice": ns,
            "brain_mask": mask_2d,
            "cam_pd": c_pd_norm,
            "cam_pd_224": np.array(Image.fromarray(c_pd_norm).resize((224, 224), Image.BILINEAR), dtype=np.float32),
            "cam_hc": c_hc_norm,
            "cam_contrast": c_contrast_norm,
        }

    energy_sum = sum(plane_energies.values())
    plane_importance = {p: round(plane_energies[p] / energy_sum * 100.0, 1) for p in PLANE_NAMES}
    for p in PLANE_NAMES:
        planes_out[p]["weight_pct"] = plane_importance[p]
        planes_out[p]["view_weight_pct"] = plane_importance[p]
    top_plane = max(PLANE_NAMES, key=lambda p: plane_importance[p])

    faith: Dict[str, Any] = {
        "brain_containment_ratio": round(containment_3d, 4),
        "brain_containment_pct": round(containment_3d * 100.0, 1),
    }
    if run_faithfulness:
        flat_cam = cam_pd_3d.reshape(-1)
        order = np.argsort(-flat_cam)
        fracs = np.array([0.0, 0.2, 1.0], dtype=np.float32)
        mean_val = x_in.mean()
        flat_x = x_in.view(1, 3, -1)

        # Build [del@0.2, del@1.0, ins@0.2] in one compact 3-volume batch
        k20 = int(round(0.2 * flat_cam.size))
        x_del20 = flat_x.clone()
        x_del20[:, :, order[:k20]] = mean_val
        x_del100 = torch.full_like(flat_x, mean_val)
        x_ins20 = torch.full_like(flat_x, mean_val)
        x_ins20[:, :, order[:k20]] = flat_x[:, :, order[:k20]]

        with torch.no_grad():
            batch_t = torch.cat([x_del20.view_as(x_in), x_del100.view_as(x_in), x_ins20.view_as(x_in)], dim=0)
            b_probs = torch.softmax(model(batch_t).float(), dim=1)[:, 1].cpu().tolist()

        del_probs = [prob_pd, b_probs[0], b_probs[1]]
        ins_probs = [b_probs[1], b_probs[2], prob_pd]

        trapz_fn = getattr(np, "trapezoid", None) or np.trapz
        faith["deletion_auc"] = round(float(trapz_fn(del_probs, fracs)), 4)
        faith["insertion_auc"] = round(float(trapz_fn(ins_probs, fracs)), 4)
        faith["orig_pd_prob"] = round(float(prob_pd), 4)
        faith["top20_deletion_drop"] = round(float(prob_pd - del_probs[1]), 4)

    dec_thresh = float(threshold) if threshold is not None else 0.50
    prediction = "Parkinson's Disease" if prob_pd >= dec_thresh else "Healthy Control"
    confidence = float(max(prob_pd, prob_hc) * 100.0)
    summary_text = (
        f"3D Volumetric MC3-18 predicted {prediction} (PD probability {prob_pd * 100:.1f}%, "
        f"confidence {confidence:.1f}%, threshold {dec_thresh:.2f}). "
        f"Top contributing plane from 3D Layer4 Grad-CAM++: {PLANE_LABELS[top_plane]} ({plane_importance[top_plane]:.1f}%). "
        f"3D brain-mask containment: {faith['brain_containment_pct']:.1f}% inside brain tissue"
        + (f" (Deletion AUC {faith['deletion_auc']:.3f}, Top-20% PD drop {faith['top20_deletion_drop'] * 100:+.1f}%)." if "deletion_auc" in faith else ".")
    )

    return {
        "prediction": prediction,
        "confidence": round(confidence, 1),
        "prob_pd": round(prob_pd * 100.0, 1),
        "prob_hc": round(prob_hc * 100.0, 1),
        "threshold": round(dec_thresh, 3),
        "model_mode": "mc3_18_3d",
        "attention_source": "3d_volumetric_gradcam",
        "method": method.lower(),
        "view_weights": [round(plane_importance[p] / 100.0, 4) for p in PLANE_NAMES],
        "plane_importance": plane_importance,
        "top_plane": top_plane,
        "top_plane_label": PLANE_LABELS[top_plane],
        "planes": planes_out,
        "ensemble_breakdown": None,
        "faithfulness": faith,
        "hotspot_3d": hotspot_3d,
        "summary_text": summary_text,
    }


def explain_mri_volume(
    model: nn.Module,
    arr: np.ndarray,
    device: torch.device = torch.device("cpu"),
    target_slice: Optional[int] = None,
    threshold: Optional[float] = None,
    method: str = "gradcam++",
    include_counterfactual: bool = True,
    run_faithfulness: bool = True,
) -> Dict[str, Any]:
    """
    Run full multi-plane inference + Grad-CAM++/LayerCAM XAI on a 3D MRI volume [Z, Y, X].
    Supports both 3D Volumetric MC3-18 and 2.5D ConvNeXt-Tiny / Ensemble models.
    """
    if isinstance(model, NeuroLensMC3_18) or getattr(model, "is_3d", False):
        return explain_mri_volume_3d(
            model=model,
            arr=arr,
            device=device,
            target_slice=target_slice,
            threshold=threshold,
            method=method,
            include_counterfactual=include_counterfactual,
            run_faithfulness=run_faithfulness,
        )
    bag_u8, views_meta = extract_ortho_bag_with_metadata(
        arr, fracs=ORTHO_FRACS, out_size=224, override_axial_slice=target_slice
    )
    views_tensor = _bag_uint8_to_tensor(bag_u8, device=device)  # [9, 3, 224, 224]

    convnext_mod, is_ensemble, ensemble_mod = resolve_convnext_model(model)
    uses_bag_attention = is_ensemble or (
        isinstance(convnext_mod, NeuroLensBackbone) and getattr(convnext_mod, "use_view_attention", False)
    )

    if is_ensemble:
        model_mode = "ensemble"
    elif uses_bag_attention:
        model_mode = "convnext_bag_attention"
    else:
        model_mode = "convnext_single_view_fallback"

    model.eval()
    ensemble_breakdown: Optional[List[Dict[str, Any]]] = None

    if uses_bag_attention:
        x_in = views_tensor.unsqueeze(0)  # [1, 9, 3, 224, 224]
        with torch.no_grad():
            if is_ensemble:
                probs_ens = ensemble_mod.predict_probs(x_in, use_tta=False).squeeze(0).cpu().numpy()
                prob_hc, prob_pd = float(probs_ens[0]), float(probs_ens[1])

                ensemble_breakdown = []
                for idx_a, arch in enumerate(ensemble_mod.archs):
                    sub_m = ensemble_mod.models[arch]
                    sub_w = float(ensemble_mod.model_weights[idx_a].item())
                    sub_logits = sub_m(x_in)
                    sub_probs = torch.softmax(sub_logits.float(), dim=-1).squeeze(0).cpu().numpy()
                    ensemble_breakdown.append(
                        {
                            "arch": arch,
                            "weight_pct": round(sub_w * 100.0, 1),
                            "prob_pd_pct": round(float(sub_probs[1]) * 100.0, 1),
                            "prob_hc_pct": round(float(sub_probs[0]) * 100.0, 1),
                            "contribution_pd_pct": round(sub_w * float(sub_probs[1]) * 100.0, 1),
                        }
                    )
                _, vw = convnext_mod.forward_bag(x_in, return_weights=True)
                view_weights = vw.squeeze(0).cpu().numpy().astype(np.float64)
            else:
                logits_bag, vw = convnext_mod.forward_bag(x_in, return_weights=True)
                probs_bag = torch.softmax(logits_bag.float(), dim=1).squeeze(0).cpu().numpy()
                prob_hc, prob_pd = float(probs_bag[0]), float(probs_bag[1])
                view_weights = vw.squeeze(0).cpu().numpy().astype(np.float64)
        attention_source = "learned_view_attention"
    else:
        # Standalone NeuroLensConvNeXtTiny (single-view checkpoint): evaluate all 9 orthogonal views
        x_in = views_tensor  # [9, 3, 224, 224]
        with torch.no_grad():
            logits_views = convnext_mod(x_in)
            probs_views = torch.softmax(logits_views.float(), dim=1).cpu().numpy()
        mean_probs = probs_views.mean(axis=0)
        prob_hc, prob_pd = float(mean_probs[0]), float(mean_probs[1])

        # Derive diagnostic salience weights from per-view classification margin
        raw_scores = np.abs(probs_views[:, 1] - 0.5) + 0.05
        view_weights = (raw_scores / raw_scores.sum()).astype(np.float64)
        attention_source = "per_view_confidence"

    view_weights = view_weights / max(1e-8, float(view_weights.sum()))

    # Plane importance percentages (Axial vs Coronal vs Sagittal)
    plane_importance = {
        "axial": round(float(view_weights[0:3].sum()) * 100.0, 1),
        "coronal": round(float(view_weights[3:6].sum()) * 100.0, 1),
        "sagittal": round(float(view_weights[6:9].sum()) * 100.0, 1),
    }
    top_plane = max(PLANE_NAMES, key=lambda p: plane_importance[p])

    # Run Multi-Scale Stage 3 + Stage 4 Grad-CAM++ / LayerCAM for Parkinson's (class_idx=1)
    cam_engine = ConvNeXtMultiScaleCAM(model, method=method)
    masks_224 = [m["brain_mask_224"] for m in views_meta]
    cams_pd_224, containments_224, _, _ = cam_engine.generate_batch(
        input_tensor=x_in,
        target_size=(224, 224),
        class_idx=1,
        brain_masks=masks_224,
    )

    cams_hc_224: Optional[List[np.ndarray]] = None
    if include_counterfactual:
        cams_hc_224, _, _, _ = cam_engine.generate_batch(
            input_tensor=x_in,
            target_size=(224, 224),
            class_idx=0,
            brain_masks=masks_224,
        )

    # Select best view per plane and compute original-resolution masked heatmaps
    planes_out: Dict[str, Dict[str, Any]] = {}
    for plane in PLANE_NAMES:
        v_idx = _select_best_plane_view(views_meta, view_weights, plane)
        meta = views_meta[v_idx]
        norm_slice = meta["norm_slice"]
        orig_mask = meta["brain_mask_orig"]
        h_orig, w_orig = norm_slice.shape

        cam_pd_orig_raw = np.array(
            Image.fromarray(cams_pd_224[v_idx]).resize((w_orig, h_orig), Image.BILINEAR),
            dtype=np.float32,
        )
        cam_pd_orig, _ = apply_brain_mask_and_normalize(cam_pd_orig_raw, brain_mask=orig_mask)

        cam_hc_orig = None
        cam_contrast_orig = None
        if cams_hc_224 is not None:
            cam_hc_orig_raw = np.array(
                Image.fromarray(cams_hc_224[v_idx]).resize((w_orig, h_orig), Image.BILINEAR),
                dtype=np.float32,
            )
            cam_hc_orig, _ = apply_brain_mask_and_normalize(cam_hc_orig_raw, brain_mask=orig_mask)
            contrast_raw = np.maximum(cam_pd_orig - cam_hc_orig, 0.0)
            cam_contrast_orig, _ = apply_brain_mask_and_normalize(contrast_raw, brain_mask=orig_mask)

        planes_out[plane] = {
            "view_idx": v_idx,
            "plane": plane,
            "plane_label": PLANE_LABELS[plane],
            "slice_idx": meta["slice_idx"],
            "total_slices": meta["total_slices"],
            "frac": meta["frac"],
            "weight_pct": plane_importance[plane],
            "view_weight_pct": round(float(view_weights[v_idx]) * 100.0, 1),
            "containment_ratio": round(float(containments_224[v_idx]), 4),
            "containment_pct": round(float(containments_224[v_idx]) * 100.0, 1),
            "norm_slice": norm_slice,
            "brain_mask": orig_mask,
            "cam_pd": cam_pd_orig,
            "cam_pd_224": cams_pd_224[v_idx],
            "cam_hc": cam_hc_orig,
            "cam_contrast": cam_contrast_orig,
        }

    # Brain-mask containment across the 3 selected plane views + Deletion/Insertion faithfulness on top view
    avg_containment = float(np.mean([planes_out[p]["containment_ratio"] for p in PLANE_NAMES]))
    top_view_idx = planes_out[top_plane]["view_idx"]

    if run_faithfulness:
        faith_target_in = x_in if uses_bag_attention else views_tensor[top_view_idx : top_view_idx + 1]
        faith = compute_faithfulness_metrics(
            model=model if uses_bag_attention else convnext_mod,
            input_tensor=faith_target_in,
            cam_224=cams_pd_224[top_view_idx],
            brain_mask_224=views_meta[top_view_idx]["brain_mask_224"],
            view_idx=top_view_idx if uses_bag_attention else 0,
            steps=6,
        )
    else:
        faith = {}

    faith["brain_containment_ratio"] = round(avg_containment, 4)
    faith["brain_containment_pct"] = round(avg_containment * 100.0, 1)

    dec_thresh = float(threshold) if threshold is not None else float(getattr(model, "threshold", 0.50))
    prediction = "Parkinson's Disease" if prob_pd >= dec_thresh else "Healthy Control"
    confidence = float(max(prob_pd, prob_hc) * 100.0)

    attn_desc = (
        "gated view-attention"
        if attention_source == "learned_view_attention"
        else "per-view diagnostic confidence"
    )
    summary_text = (
        f"Predicted {prediction} (PD probability {prob_pd * 100:.1f}%, model confidence {confidence:.1f}%, "
        f"threshold {dec_thresh:.2f}). Top contributing plane via {attn_desc}: "
        f"{PLANE_LABELS[top_plane]} ({plane_importance[top_plane]:.1f}%). "
        f"Brain-mask focus containment: {faith['brain_containment_pct']:.1f}% inside skull-stripped tissue"
        + (
            f" (Deletion AUC {faith['deletion_auc']:.3f}, Top-20% PD drop {faith['top20_deletion_drop'] * 100:+.1f}%)."
            if "deletion_auc" in faith
            else "."
        )
    )

    return {
        "prediction": prediction,
        "confidence": round(confidence, 1),
        "prob_pd": round(prob_pd * 100.0, 1),
        "prob_hc": round(prob_hc * 100.0, 1),
        "threshold": round(dec_thresh, 3),
        "model_mode": model_mode,
        "attention_source": attention_source,
        "method": method.lower(),
        "view_weights": [round(float(w), 4) for w in view_weights],
        "plane_importance": plane_importance,
        "top_plane": top_plane,
        "top_plane_label": PLANE_LABELS[top_plane],
        "planes": planes_out,
        "ensemble_breakdown": ensemble_breakdown,
        "faithfulness": faith,
        "summary_text": summary_text,
    }


# ─────────────────────────────────────────────────────────────────────────────
# Checkpoint Auto-Loader & Validation Overlay Exporter / CLI
# ─────────────────────────────────────────────────────────────────────────────
def load_convnext_checkpoint_auto(
    ckpt_path: Optional[Path] = None,
    device: torch.device = torch.device("cpu"),
) -> Tuple[nn.Module, str]:
    """
    Auto-load NeuroLensEnsemble, NeuroLensMC3_18 (3D), NeuroLensBackbone, or NeuroLensConvNeXtTiny
    without breaking existing `best_convnext_tiny.pth` or `best_mc3_18*.pth` checkpoints.
    """
    if ckpt_path is None:
        mc3_candidates = sorted((BASE_DIR / "data").glob("best_mc3_18*.pth"))
        candidates = [
            BASE_DIR / "data" / "best_ensemble.pth",
            *mc3_candidates,
            BASE_DIR / "data" / "best_convnext_tiny.pth",
            BASE_DIR / "best_convnext_tiny.pth",
        ]
        ckpt_path = next((p for p in candidates if p.exists()), None)
        if ckpt_path is None:
            raise FileNotFoundError(
                "No checkpoint found in data/best_ensemble.pth, data/best_mc3_18*.pth, or data/best_convnext_tiny.pth."
            )

    ckpt_path = Path(ckpt_path)
    payload = torch.load(ckpt_path, map_location=device, weights_only=False)

    if isinstance(payload, dict) and "archs" in payload and "state_dicts" in payload:
        ensemble, _ = load_ensemble_checkpoint(ckpt_path, device=device)
        return ensemble, f"NeuroLensEnsemble ({payload['archs']}) from {ckpt_path}"

    state_dict = payload["state_dict"] if (isinstance(payload, dict) and "state_dict" in payload) else payload
    if isinstance(state_dict, dict) and any("stem.0.weight" in k for k in state_dict):
        m = build_model(num_classes=2, pretrained=False, device=device, arch="mc3_18")
        # Normalize keys to match `backbone.*` prefix on NeuroLensMC3_18
        norm_sd = {
            (k if k.startswith("backbone.") else f"backbone.{k}"): v
            for k, v in state_dict.items()
        }
        m.load_state_dict(norm_sd)
        m.eval()
        return m, f"NeuroLensMC3_18 (3D Volumetric) from {ckpt_path}"

    if isinstance(state_dict, dict) and any(k.startswith("head.") or k.startswith("view_attn.") for k in state_dict):
        has_attn = any(k.startswith("view_attn.") for k in state_dict)
        m = build_model(
            num_classes=2,
            pretrained=False,
            device=device,
            arch="convnext_tiny",
            use_view_attention=has_attn,
        )
        m.load_state_dict(state_dict)
        m.eval()
        return m, f"NeuroLensBackbone(convnext_tiny, attn={has_attn}) from {ckpt_path}"

    m = build_model(
        num_classes=2,
        pretrained=False,
        device=device,
        arch="convnext_tiny",
        use_view_attention=False,
    )
    m.load_state_dict(state_dict)
    m.eval()
    return m, f"NeuroLensConvNeXtTiny from {ckpt_path}"


def save_multiplane_overlay_figure(xai_result: Dict[str, Any], out_path: Path, subject_id: str = "Subject") -> None:
    """Save a 3-plane Grad-CAM++ clinical overlay + plane importance summary figure."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.8), dpi=180)
    fig.patch.set_facecolor("#07090e")

    for ax, plane in zip(axes, PLANE_NAMES):
        pdata = xai_result["planes"][plane]
        ax.set_facecolor("#07090e")
        ax.imshow(pdata["norm_slice"], cmap="gray", aspect="equal")
        overlay_masked = np.ma.masked_where(pdata["cam_pd"] <= 0.05, pdata["cam_pd"])
        ax.imshow(overlay_masked, cmap="jet", alpha=0.58, aspect="equal", vmin=0.0, vmax=1.0)
        ax.axis("off")
        ax.set_title(
            f"{pdata['plane_label']} (Slice {pdata['slice_idx']}/{pdata['total_slices']})\n"
            f"Importance: {pdata['weight_pct']:.1f}% | Brain Focus: {pdata['containment_pct']:.1f}%",
            color="#e2e8f0",
            fontsize=9.5,
            fontweight="bold",
            pad=8,
        )

    faith = xai_result["faithfulness"]
    fig.suptitle(
        f"NeuroLens XAI — {subject_id} | Pred: {xai_result['prediction']} "
        f"(P(PD)={xai_result['prob_pd']:.1f}%) | "
        f"DelAUC={faith.get('deletion_auc', 0.0):.3f} | InsAUC={faith.get('insertion_auc', 0.0):.3f}",
        color="#f8fafc",
        fontsize=11,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=[0, 0, 1, 0.92])
    plt.savefig(out_path, facecolor=fig.get_facecolor(), edgecolor="none")
    plt.close(fig)


def _create_synthetic_brain_volume(shape: Tuple[int, int, int] = (128, 128, 128), seed: int = 7) -> np.ndarray:
    """Create a realistic skull-stripped synthetic 3D brain phantom for smoke testing when NIfTI data is absent."""
    rng = np.random.RandomState(seed)
    z, y, x = np.ogrid[: shape[0], : shape[1], : shape[2]]
    cz, cy, cx = shape[0] / 2.0, shape[1] / 2.0, shape[2] / 2.0
    ellipsoid = ((z - cz) / (shape[0] * 0.36)) ** 2 + ((y - cy) / (shape[1] * 0.40)) ** 2 + ((x - cx) / (shape[2] * 0.34)) ** 2
    brain_mask = ellipsoid <= 1.0
    vol = np.zeros(shape, dtype=np.float32)
    # Midbrain / substantia nigra hyperintensity structure + cortical gradient
    midbrain = ((z - cz) / 10.0) ** 2 + ((y - cy) / 12.0) ** 2 + ((x - cx) / 12.0) ** 2 <= 1.0
    grad_field = np.broadcast_to(0.55 + 0.25 * np.sin(z * 0.15), shape)
    vol[brain_mask] = grad_field[brain_mask] + 0.1 * rng.randn(int(brain_mask.sum()))
    vol[midbrain] += 0.35
    vol[~brain_mask] = 0.0
    return np.clip(vol, 0.0, 2.0).astype(np.float32)


def run_smoke_test(ckpt_path: Optional[Path] = None, output_dir: Path = BASE_DIR / "data" / "xai_validation") -> None:
    """Verify multi-scale Grad-CAM++, masking, bag attention, ensemble & faithfulness on a dummy volume."""
    device = torch.device("cpu")
    vol = _create_synthetic_brain_volume()

    models_to_test: List[Tuple[str, nn.Module]] = []
    if ckpt_path is not None or (BASE_DIR / "best_convnext_tiny.pth").exists() or (BASE_DIR / "data" / "best_convnext_tiny.pth").exists():
        loaded_m, desc = load_convnext_checkpoint_auto(ckpt_path=ckpt_path, device=device)
        models_to_test.append((f"checkpoint ({desc})", loaded_m))
    else:
        m_single = build_model(num_classes=2, pretrained=False, device=device, arch="convnext_tiny", use_view_attention=False)
        models_to_test.append(("NeuroLensConvNeXtTiny(untrained)", m_single))

    m_bag = build_model(num_classes=2, pretrained=False, device=device, arch="convnext_tiny", use_view_attention=True)
    m_bag.eval()
    models_to_test.append(("NeuroLensBackbone(convnext_tiny, attn=True)", m_bag))

    ens = NeuroLensEnsemble({"convnext_tiny": m_bag}, {"convnext_tiny": 1.0}, threshold=0.50).to(device)
    ens.eval()
    models_to_test.append(("NeuroLensEnsemble(convnext_tiny)", ens))

    for label, mdl in models_to_test:
        res = explain_mri_volume(
            model=mdl,
            arr=vol,
            device=device,
            method="gradcam++",
            include_counterfactual=True,
            run_faithfulness=True,
        )
        # Assert background pixels outside brain mask are strictly zero
        for plane in PLANE_NAMES:
            pdata = res["planes"][plane]
            bg_max = float(pdata["cam_pd"][~pdata["brain_mask"]].max()) if np.any(~pdata["brain_mask"]) else 0.0
            assert bg_max == 0.0, f"Background leakage detected in {plane}: {bg_max}"

        faith = res["faithfulness"]
        print(
            f"[SMOKE OK] {label}\n"
            f"  mode={res['model_mode']} | pred={res['prediction']} | P(PD)={res['prob_pd']}% | "
            f"planes={res['plane_importance']} | containment={faith['brain_containment_pct']}% | "
            f"del_auc={faith['deletion_auc']} | ins_auc={faith['insertion_auc']} | "
            f"top20_drop={faith['top20_deletion_drop']}",
            flush=True,
        )

    out_png = Path(output_dir) / "smoke_test_multiplane_xai.png"
    save_multiplane_overlay_figure(res, out_png, subject_id="SyntheticPhantom")
    print(f"Saved sample smoke-test multi-plane overlay to {out_png}", flush=True)


def run_validation_cli(args: argparse.Namespace) -> None:
    import pandas as pd
    import SimpleITK as sitk

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.smoke_test:
        run_smoke_test(ckpt_path=Path(args.checkpoint) if args.checkpoint else None, output_dir=out_dir)
        return

    model, desc = load_convnext_checkpoint_auto(
        ckpt_path=Path(args.checkpoint) if args.checkpoint else None,
        device=device,
    )
    print(f"Loaded: {desc}")

    targets: List[Tuple[str, Path]] = []
    if args.nifti:
        p = Path(args.nifti)
        if not p.exists():
            raise FileNotFoundError(f"NIfTI file not found: {p}")
        targets.append((p.name.replace("_prep.nii.gz", ""), p))
    else:
        data_dir = Path(args.data_dir) if args.data_dir else find_nifti_processed_dir()
        splits_path = Path(args.splits_json)
        subject_ids: List[str] = []
        if splits_path.exists():
            with open(splits_path, "r") as f:
                splits = json.load(f)
            subject_ids = list(splits.get("val", [])) + list(splits.get("test", []))
        if subject_ids and data_dir.exists():
            for sid in subject_ids:
                cand = data_dir / f"{sid}_prep.nii.gz"
                if cand.exists():
                    targets.append((str(sid), cand))
                if len(targets) >= args.num_subjects:
                    break
        elif data_dir.exists():
            for cand in sorted(data_dir.glob("*_prep.nii.gz"))[: args.num_subjects]:
                targets.append((cand.name.replace("_prep.nii.gz", ""), cand))

    if not targets:
        print("No local validation NIfTI volumes found; running synthetic volume smoke test instead.")
        run_smoke_test(ckpt_path=Path(args.checkpoint) if args.checkpoint else None, output_dir=out_dir)
        return

    rows: List[Dict[str, Any]] = []
    for sid, nifti_path in targets:
        arr = sitk.GetArrayFromImage(sitk.ReadImage(str(nifti_path)))
        res = explain_mri_volume(
            model=model,
            arr=arr,
            device=device,
            method=args.method,
            include_counterfactual=True,
            run_faithfulness=True,
        )
        overlay_path = out_dir / f"{sid}_multiplane_xai.png"
        save_multiplane_overlay_figure(res, overlay_path, subject_id=f"Subject {sid}")

        faith = res["faithfulness"]
        row = {
            "subject_id": sid,
            "prediction": res["prediction"],
            "prob_pd_pct": res["prob_pd"],
            "confidence_pct": res["confidence"],
            "top_plane": res["top_plane"],
            "axial_pct": res["plane_importance"]["axial"],
            "coronal_pct": res["plane_importance"]["coronal"],
            "sagittal_pct": res["plane_importance"]["sagittal"],
            "brain_containment_pct": faith["brain_containment_pct"],
            "deletion_auc": faith["deletion_auc"],
            "insertion_auc": faith["insertion_auc"],
            "top20_deletion_drop": faith["top20_deletion_drop"],
            "random20_deletion_drop": faith["random20_deletion_drop"],
            "faithfulness_delta": faith["faithfulness_delta"],
            "overlay_path": str(overlay_path),
        }
        rows.append(row)
        print(
            f"[{sid}] Pred={res['prediction']} ({res['prob_pd']}%) | Top={res['top_plane_label']} | "
            f"Contain={faith['brain_containment_pct']}% | DelAUC={faith['deletion_auc']} | "
            f"InsAUC={faith['insertion_auc']} -> {overlay_path.name}"
        )

    df = pd.DataFrame(rows)
    csv_path = out_dir / "faithfulness_metrics.csv"
    df.to_csv(csv_path, index=False)
    print(f"\nSaved XAI faithfulness report to {csv_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="NeuroLens AI Multi-Plane ConvNeXt-Tiny XAI & Faithfulness Validator")
    parser.add_argument("--checkpoint", type=str, default=None, help="Path to .pth checkpoint")
    parser.add_argument("--data-dir", type=str, default=None, help="Path to preprocessed NIfTI folder")
    parser.add_argument("--splits-json", type=str, default=str(BASE_DIR / "data" / "dataset_splits.json"))
    parser.add_argument("--nifti", type=str, default=None, help="Optional single NIfTI file to explain")
    parser.add_argument("--num-subjects", type=int, default=5)
    parser.add_argument("--output-dir", type=str, default=str(BASE_DIR / "data" / "xai_validation"))
    parser.add_argument("--method", type=str, default="gradcam++", choices=["gradcam++", "layercam", "hybrid", "gradcam"])
    parser.add_argument("--smoke-test", action="store_true", help="Run smoke test across all ConvNeXt-Tiny model wrappers")
    run_validation_cli(parser.parse_args())
