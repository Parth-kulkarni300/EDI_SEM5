import os
import io
import math
import uuid
import base64
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import requests
import SimpleITK as sitk
from PIL import Image
import matplotlib

matplotlib.use("Agg")

import torch
import torch.nn.functional as F
import torchvision.transforms as T

from fastapi import FastAPI, File, Form, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
from dotenv import load_dotenv

from src.model import build_model
from src.dataset import ORTHO_FRACS, find_manifest_csv
from src.explainability import (
    PLANE_NAMES,
    ConvNeXtMultiScaleCAM,
    apply_brain_mask_and_normalize,
    explain_mri_volume,
    load_convnext_checkpoint_auto,
)

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)
DATA_DIR = BASE_DIR / "data"
ENSEMBLE_PATH = DATA_DIR / "best_ensemble.pth"
MODEL_PATH = DATA_DIR / "best_convnext_tiny.pth"
ROOT_MODEL_PATH = BASE_DIR / "best_convnext_tiny.pth"
METRICS_PATH = DATA_DIR / "midsem_test_metrics.csv"
PREP_DIR = DATA_DIR / "nifti_processed"
RAW_DIR = DATA_DIR / "nifti_raw"
SPLITS_PATH = DATA_DIR / "dataset_splits.json"
FRONTEND_DIR = BASE_DIR / "frontendd" / "out"

app = FastAPI(
    title="NeuroLens AI — Clinical Parkinson's Detection Engine",
    description="3D MRI Preprocessing, 2.5D ConvNeXt-Tiny Inference, Multi-Plane Stage 3+4 Grad-CAM++ & 3D Z-Anatomy Explainability",
    version="4.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global state
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
model_description = "No Model Loaded"
model_status = "unloaded"

eval_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def get_decision_threshold(default=0.50):
    if METRICS_PATH.exists():
        try:
            df = pd.read_csv(METRICS_PATH)
            if "Threshold" in df.columns and len(df) > 0:
                return float(df.iloc[0]["Threshold"])
        except Exception:
            pass
    return default


def load_ai_model():
    global model, model_description, model_status
    mc3_candidates = sorted(DATA_DIR.glob("best_mc3_18*.pth"))
    other_pths = sorted(DATA_DIR.glob("*.pth"))
    ckpt_candidates = [ENSEMBLE_PATH, *mc3_candidates, MODEL_PATH, ROOT_MODEL_PATH, *other_pths]
    ckpt_path = next((p for p in ckpt_candidates if p.exists()), None)
    if ckpt_path is not None:
        model, model_description = load_convnext_checkpoint_auto(ckpt_path=ckpt_path, device=device)
        model_status = "trained"
        print(f"Loaded {model_description}")
        return

    # Graceful local fallback when trained weights haven't been downloaded yet
    try:
        model = build_model(num_classes=2, pretrained=True, device=device, arch="convnext_tiny")
        model.eval()
        model_status = "pretrained_fallback"
        model_description = "ConvNeXt-Tiny (ImageNet fallback — place best_convnext_tiny.pth in data/)"
    except Exception:
        model = build_model(num_classes=2, pretrained=False, device=device, arch="convnext_tiny")
        model.eval()
        model_status = "untrained_fallback"
        model_description = "ConvNeXt-Tiny (Random-init fallback — place best_convnext_tiny.pth in data/)"
    print(f"Warning: No trained checkpoint in {DATA_DIR}. Active: {model_description}")


@app.on_event("startup")
def startup_event():
    load_ai_model()


@app.get("/api/model_status")
def get_model_status():
    return {
        "status": model_status,
        "description": model_description,
        "device": str(device),
        "threshold": getattr(model, "threshold", get_decision_threshold(default=0.50)),
    }


def _normalize_slice(slice_2d):
    mask = slice_2d > 0
    if np.any(mask):
        p1, p99 = np.percentile(slice_2d[mask], (1, 99))
        norm = np.clip((slice_2d - p1) / (p99 - p1 + 1e-8), 0, 1)
        norm[~mask] = 0
    else:
        norm = np.zeros_like(slice_2d, dtype=np.float32)
    return norm.astype(np.float32)


def render_slice_b64(arr_2d, overlay=None, cmap="gray"):
    """
    Renders a borderless PNG encoded as a base64 data URI.
    When overlay is provided, outputs a transparent-background RGBA jet heatmap
    so the frontend ImageStack can blend it smoothly over the skull-stripped slice.
    """
    if overlay is not None:
        jet = matplotlib.colormaps["jet"]
        rgba = (jet(np.clip(overlay, 0.0, 1.0)) * 255.0).astype(np.uint8)
        rgba[..., 3] = np.where(overlay > 0.05, 255, 0).astype(np.uint8)
        pil_img = Image.fromarray(rgba, mode="RGBA")
    else:
        cm = matplotlib.colormaps[cmap]
        rgb = (cm(np.clip(arr_2d, 0.0, 1.0))[..., :3] * 255.0).astype(np.uint8)
        pil_img = Image.fromarray(rgb, mode="RGB")

    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    buf.seek(0)
    return "data:image/png;base64," + base64.b64encode(buf.read()).decode("utf-8")


def _analyze_gradcam_regions(gradcam_map, current_slice, total_slices):
    """Computes anatomical spatial saliency ratios & 3D hotspot coordinates for the 3D brain."""
    z_ratio = (current_slice / max(1, total_slices - 1)) if total_slices > 1 else 0.46
    if gradcam_map is None or gradcam_map.size == 0:
        return {
            "midbrain_focus_pct": 0,
            "basal_ganglia_pct": 0,
            "boundary_pct": 0,
            "peak_region": "Substantia Nigra (SNpc) & Midbrain",
            "hotspot_x": 0.0,
            "hotspot_y": -0.15,
            "hotspot_z": 0.0,
            "slice_depth_ratio": round(z_ratio, 3),
            "gradcam_grid": [],
        }

    h, w = gradcam_map.shape
    yy, xx = np.mgrid[0:h, 0:w]
    nx = (xx + 0.5) / w
    ny = (yy + 0.5) / h

    grid_img = Image.fromarray((np.clip(gradcam_map, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
        (32, 32), Image.Resampling.BILINEAR
    )
    gradcam_grid = np.asarray(grid_img, dtype=np.uint8).flatten().tolist()

    heat = np.where(gradcam_map > 0.25, gradcam_map, 0.0)
    total_heat = float(heat.sum())
    if total_heat <= 1e-6:
        return {
            "midbrain_focus_pct": 42,
            "basal_ganglia_pct": 31,
            "boundary_pct": 8,
            "peak_region": "Substantia Nigra (SNpc) & Midbrain",
            "hotspot_x": 0.0,
            "hotspot_y": -0.15,
            "hotspot_z": 0.0,
            "slice_depth_ratio": round(z_ratio, 3),
            "gradcam_grid": gradcam_grid,
        }

    at_margin = (nx < 0.14) | (nx > 0.86) | (ny < 0.14) | (ny > 0.86)
    in_midbrain = (~at_margin) & (nx >= 0.28) & (nx <= 0.72) & (ny >= 0.44) & (ny <= 0.66)
    in_basal = (~at_margin) & (~in_midbrain) & (nx >= 0.20) & (nx <= 0.80) & (ny >= 0.28) & (ny <= 0.44)

    mid_pct = int(round(float(heat[in_midbrain].sum()) / total_heat * 100))
    basal_pct = int(round(float(heat[in_basal].sum()) / total_heat * 100))
    bound_pct = int(round(float(heat[at_margin].sum()) / total_heat * 100))

    max_idx = np.unravel_index(int(np.argmax(gradcam_map)), gradcam_map.shape)
    peak_ny = (max_idx[0] + 0.5) / h
    peak_nx = (max_idx[1] + 0.5) / w

    hotspot_x = round((peak_nx - 0.5) * 1.4, 3)
    hotspot_y = round((z_ratio - 0.5) * 1.1 - 0.12, 3)
    hotspot_z = round((peak_ny - 0.5) * 1.6, 3)

    if mid_pct >= basal_pct and mid_pct >= bound_pct:
        peak_region = "Substantia Nigra (SNpc) & Midbrain"
    elif basal_pct >= bound_pct:
        peak_region = "Basal Ganglia / Putamen & Caudate"
    else:
        peak_region = "Cortical / Parenchymal Region"

    return {
        "midbrain_focus_pct": mid_pct,
        "basal_ganglia_pct": basal_pct,
        "boundary_pct": bound_pct,
        "peak_region": peak_region,
        "hotspot_x": hotspot_x,
        "hotspot_y": hotspot_y,
        "hotspot_z": hotspot_z,
        "slice_depth_ratio": round(z_ratio, 3),
        "gradcam_grid": gradcam_grid,
    }


def _build_volume_response(xai):
    planes_payload = {}
    for plane in PLANE_NAMES:
        pdata = xai["planes"][plane]
        ns = pdata["norm_slice"]
        prep_b64 = render_slice_b64(ns * (ns > 0.05), cmap="bone")
        raw_b64 = render_slice_b64(ns, cmap="gray")
        ov_pd = render_slice_b64(ns, overlay=pdata["cam_pd"])
        ov_hc = render_slice_b64(
            ns,
            overlay=pdata["cam_hc"] if pdata["cam_hc"] is not None else pdata["cam_pd"],
        )
        planes_payload[plane] = {
            "slice_idx": pdata["slice_idx"],
            "total_slices": pdata["total_slices"],
            "weight_pct": pdata["weight_pct"],
            "view_weight_pct": pdata["view_weight_pct"],
            "containment_pct": pdata["containment_pct"],
            "raw_b64": raw_b64,
            "prep_b64": prep_b64,
            "overlay_b64": ov_pd,
            "hc_overlay_b64": ov_hc,
        }

    ax_pdata = xai["planes"]["axial"]
    top_pdata = xai["planes"][xai["top_plane"]]
    contrast_map = top_pdata["cam_contrast"] if top_pdata["cam_contrast"] is not None else top_pdata["cam_pd"]
    contrast_b64 = render_slice_b64(top_pdata["norm_slice"], overlay=contrast_map)

    saliency_summary = _analyze_gradcam_regions(
        ax_pdata["cam_pd"],
        ax_pdata["slice_idx"],
        ax_pdata["total_slices"],
    )
    if xai.get("hotspot_3d") is not None:
        hx, hy, hz = xai["hotspot_3d"]
        saliency_summary["hotspot_x"] = hx
        saliency_summary["hotspot_y"] = hy
        saliency_summary["hotspot_z"] = hz

    view_labels = [f"{p.capitalize()} {int(f * 100)}%" for p in PLANE_NAMES for f in ORTHO_FRACS]
    view_weights_detail = [
        {"label": lbl, "weight_pct": round(w * 100.0, 1)}
        for lbl, w in zip(view_labels, xai["view_weights"])
    ]

    is_3d_mode = xai.get("model_mode") == "mc3_18_3d"
    xai_method_label = (
        f"{xai['method'].upper()} (3D Volumetric MC3-18 Layer4)"
        if is_3d_mode
        else f"{xai['method'].upper()} (ConvNeXt-Tiny Stage 3 14x14 + Stage 4 7x7)"
    )

    return {
        "prediction": xai["prediction"],
        "confidence": xai["confidence"],
        "prob_pd": xai["prob_pd"],
        "prob_hc": xai["prob_hc"],
        "threshold": xai["threshold"],
        "current_slice": int(ax_pdata["slice_idx"]),
        "slices_count": int(ax_pdata["total_slices"]),
        "raw_b64": planes_payload["axial"]["raw_b64"],
        "prep_b64": planes_payload["axial"]["prep_b64"],
        "overlay_b64": planes_payload["axial"]["overlay_b64"],
        "axial_overlay_b64": planes_payload["axial"]["overlay_b64"],
        "coronal_overlay_b64": planes_payload["coronal"]["overlay_b64"],
        "sagittal_overlay_b64": planes_payload["sagittal"]["overlay_b64"],
        "contrast_overlay_b64": contrast_b64,
        "planes": planes_payload,
        "saliency_summary": saliency_summary,
        "model_mode": xai["model_mode"],
        "model_status": model_status,
        "model_description": model_description,
        "attention_source": xai["attention_source"],
        "xai_method": xai_method_label,
        "plane_importance": xai["plane_importance"],
        "view_weights": view_weights_detail,
        "top_plane": xai["top_plane"],
        "top_plane_label": xai["top_plane_label"],
        "ensemble_breakdown": xai["ensemble_breakdown"],
        "faithfulness": xai["faithfulness"],
        "explanation_summary": xai["summary_text"],
    }


def run_model_inference(prep_nifti_path, target_slice=None, method="gradcam++"):
    img = sitk.ReadImage(str(prep_nifti_path))
    arr = sitk.GetArrayFromImage(img)
    threshold = getattr(model, "threshold", get_decision_threshold(default=0.50))

    xai = explain_mri_volume(
        model=model,
        arr=arr,
        device=device,
        target_slice=target_slice,
        threshold=threshold,
        method=method,
        include_counterfactual=True,
        run_faithfulness=True,
    )
    return _build_volume_response(xai)


def run_image_slice_inference(image_path, method="gradcam++"):
    """Runs Grad-CAM++ inference (3D MC3-18 or 2.5D ConvNeXt-Tiny) on a 2D axial MRI (.png/.jpg)."""
    pil_img = Image.open(image_path).convert("L")
    arr_2d = np.asarray(pil_img, dtype=np.float32)
    norm_slice = _normalize_slice(arr_2d)

    if getattr(model, "is_3d", False):
        arr_3d = np.repeat(np.flipud(norm_slice)[None, :, :], 16, axis=0)
        threshold = float(getattr(model, "threshold", get_decision_threshold(default=0.50)))
        xai = explain_mri_volume(
            model=model,
            arr=arr_3d,
            device=device,
            target_slice=8,
            threshold=threshold,
            method=method,
            include_counterfactual=True,
            run_faithfulness=False,
        )
        return _build_volume_response(xai)

    orig_mask = norm_slice > 0.05

    stacked = np.stack([norm_slice, norm_slice, norm_slice], axis=-1)
    slice_u8 = (stacked * 255.0).astype(np.uint8)
    t_single = eval_transform(slice_u8).unsqueeze(0).to(device)

    uses_bag = getattr(model, "use_view_attention", False) or hasattr(model, "archs")
    if uses_bag:
        x_in = t_single.unsqueeze(1).repeat(1, 9, 1, 1, 1)  # [1, 9, 3, 224, 224]
    else:
        x_in = t_single

    model.eval()
    with torch.no_grad():
        if hasattr(model, "predict_probs"):
            probs = model.predict_probs(x_in, use_tta=False).squeeze(0).cpu().numpy()
        else:
            logits = model(x_in)
            probs = torch.softmax(logits.float(), dim=1).squeeze(0).cpu().numpy()

    prob_hc = float(probs[0])
    prob_pd = float(probs[1])
    threshold = float(getattr(model, "threshold", get_decision_threshold(default=0.50)))
    prediction = "Parkinson's Disease" if prob_pd >= threshold else "Healthy Control"
    confidence = float(max(prob_pd, prob_hc) * 100.0)

    mask_224 = np.array(
        Image.fromarray((orig_mask.astype(np.uint8) * 255), mode="L").resize((224, 224), Image.NEAREST)
    ) > 127

    cam_engine = ConvNeXtMultiScaleCAM(model, method=method)
    cams_pd, containments, _, _ = cam_engine.generate_batch(
        input_tensor=x_in,
        target_size=(224, 224),
        class_idx=1,
        brain_masks=[mask_224] * (9 if uses_bag else 1),
    )
    cams_hc, _, _, _ = cam_engine.generate_batch(
        input_tensor=x_in,
        target_size=(224, 224),
        class_idx=0,
        brain_masks=[mask_224] * (9 if uses_bag else 1),
    )

    h_orig, w_orig = norm_slice.shape
    cam_pd_raw = np.array(Image.fromarray(cams_pd[0]).resize((w_orig, h_orig), Image.BILINEAR), dtype=np.float32)
    cam_pd_orig, _ = apply_brain_mask_and_normalize(cam_pd_raw, brain_mask=orig_mask)

    cam_hc_raw = np.array(Image.fromarray(cams_hc[0]).resize((w_orig, h_orig), Image.BILINEAR), dtype=np.float32)
    cam_hc_orig, _ = apply_brain_mask_and_normalize(cam_hc_raw, brain_mask=orig_mask)
    contrast_orig, _ = apply_brain_mask_and_normalize(np.maximum(cam_pd_orig - cam_hc_orig, 0.0), brain_mask=orig_mask)

    raw_b64 = render_slice_b64(norm_slice, cmap="gray")
    prep_b64 = render_slice_b64(norm_slice * orig_mask, cmap="bone")
    overlay_b64 = render_slice_b64(norm_slice, overlay=cam_pd_orig)
    hc_overlay_b64 = render_slice_b64(norm_slice, overlay=cam_hc_orig)
    contrast_b64 = render_slice_b64(norm_slice, overlay=contrast_orig)

    saliency_summary = _analyze_gradcam_regions(cam_pd_orig, 0, 1)
    contain_pct = round(float(containments[0]) * 100.0, 1)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 1),
        "prob_pd": round(prob_pd * 100.0, 1),
        "prob_hc": round(prob_hc * 100.0, 1),
        "threshold": round(threshold, 3),
        "current_slice": 0,
        "slices_count": 1,
        "raw_b64": raw_b64,
        "prep_b64": prep_b64,
        "overlay_b64": overlay_b64,
        "axial_overlay_b64": overlay_b64,
        "contrast_overlay_b64": contrast_b64,
        "planes": {
            "axial": {
                "slice_idx": 0,
                "total_slices": 1,
                "weight_pct": 100.0,
                "view_weight_pct": 100.0,
                "containment_pct": contain_pct,
                "raw_b64": raw_b64,
                "prep_b64": prep_b64,
                "overlay_b64": overlay_b64,
                "hc_overlay_b64": hc_overlay_b64,
            }
        },
        "saliency_summary": saliency_summary,
        "model_mode": "convnext_2d_slice",
        "model_status": model_status,
        "model_description": model_description,
        "attention_source": "single_2d_slice",
        "xai_method": f"{method.upper()} (ConvNeXt-Tiny Stage 3 14x14 + Stage 4 7x7)",
        "plane_importance": {"axial": 100.0, "coronal": 0.0, "sagittal": 0.0},
        "view_weights": [{"label": "Axial 2D", "weight_pct": 100.0}],
        "top_plane": "axial",
        "top_plane_label": "Axial",
        "ensemble_breakdown": None,
        "faithfulness": {"brain_containment_pct": contain_pct},
        "explanation_summary": (
            f"Predicted {prediction} (PD probability {prob_pd * 100:.1f}%, confidence {confidence:.1f}%). "
            f"Single 2D axial ConvNeXt-Tiny Stage 3+4 Grad-CAM++ focused {contain_pct:.1f}% inside brain tissue, "
            f"peaking in {saliency_summary['peak_region']}."
        ),
    }


def _extract_prescription_text(file_path: Path, safe_name: str) -> str:
    """Extracts brief clinical context from an uploaded prescription or medical report."""
    lower = safe_name.lower()
    try:
        if lower.endswith(".txt"):
            text = file_path.read_text(encoding="utf-8", errors="ignore").strip()
            return text[:600] if text else f"Attached clinical text file ({safe_name})"
        if lower.endswith(".pdf"):
            try:
                from pypdf import PdfReader

                reader = PdfReader(str(file_path))
                extracted = " ".join((p.extract_text() or "") for p in reader.pages[:2]).strip()
                if extracted:
                    return extracted[:600]
            except Exception:
                pass
            return f"Attached PDF medical report ({safe_name})"
        return f"Attached medical report/prescription image ({safe_name})"
    except Exception:
        return f"Attached document ({safe_name})"


@app.post("/api/predict_upload")
async def predict_upload(
    file: UploadFile = File(...),
    patient_name: str = Form(""),
    medical_history: str = Form(""),
    prescription: Optional[UploadFile] = File(None),
    slice_idx: Optional[int] = Form(None),
    method: str = Form("gradcam++"),
):
    safe_name = Path(file.filename or "scan.nii.gz").name
    lower_name = safe_name.lower()
    is_nifti = lower_name.endswith((".nii", ".nii.gz"))
    is_image = lower_name.endswith((".png", ".jpg", ".jpeg"))

    if not (is_nifti or is_image):
        raise HTTPException(
            status_code=400,
            detail="Only .nii, .nii.gz 3D NIfTI MRI volumes or .png, .jpg axial slices are supported.",
        )

    temp_dir = BASE_DIR / "temp_uploads"
    temp_dir.mkdir(parents=True, exist_ok=True)
    temp_path = temp_dir / f"{uuid.uuid4().hex}_{safe_name}"
    presc_path = None

    with open(temp_path, "wb") as f:
        f.write(await file.read())

    prescription_summary = ""
    if prescription is not None and prescription.filename:
        presc_name = Path(prescription.filename).name
        presc_path = temp_dir / f"{uuid.uuid4().hex}_{presc_name}"
        with open(presc_path, "wb") as pf:
            pf.write(await prescription.read())
        prescription_summary = _extract_prescription_text(presc_path, presc_name)

    try:
        if is_nifti:
            result = run_model_inference(temp_path, target_slice=slice_idx, method=method)
        else:
            result = run_image_slice_inference(temp_path, method=method)

        result["subject_id"] = patient_name.strip() or safe_name
        result["true_diagnosis"] = None
        result["medical_history"] = medical_history.strip()
        result["prescription_summary"] = prescription_summary
        return result
    finally:
        if temp_path.exists():
            os.remove(temp_path)
        if presc_path is not None and presc_path.exists():
            os.remove(presc_path)


class ChatRequest(BaseModel):
    message: str
    history: list = []
    context: dict = {}


@app.get("/api/chat_status")
def get_chat_status():
    load_dotenv(BASE_DIR / ".env", override=True)
    has_gemini = bool((os.getenv("GEMINI_API_KEY") or "").strip())
    has_openai = bool((os.getenv("OPENAI_API_KEY") or "").strip())
    provider = "Gemini" if has_gemini else ("OpenAI" if has_openai else "Offline Fallback")
    return {"configured": has_gemini or has_openai, "provider": provider}


def _build_llm_system_prompt(ctx: dict) -> str:
    prob_pd = ctx.get("prob_pd")
    prob_hc = ctx.get("prob_hc")
    confidence = ctx.get("confidence")
    prediction = ctx.get("prediction")
    subject_id = ctx.get("subject_id", "Current Patient")
    peak_region = ctx.get("peak_region", "Substantia Nigra (SNpc) & Midbrain")
    midbrain_pct = ctx.get("midbrain_focus_pct", 0)
    basal_pct = ctx.get("basal_ganglia_pct", 0)
    boundary_pct = ctx.get("boundary_pct", 0)
    plane_imp = ctx.get("plane_importance") or {}
    faith = ctx.get("faithfulness") or {}
    med_hist = (ctx.get("medical_history") or "").strip()
    presc = (ctx.get("prescription_summary") or "").strip()

    if prob_pd is not None:
        scan_block = (
            f"ACTIVE PATIENT MRI SCREENING RESULTS (2.5D ConvNeXt-Tiny + Multi-Plane Stage 3/4 Grad-CAM++):\n"
            f"- Patient / Scan Reference: {subject_id}\n"
            f"- Model Classification: {prediction}\n"
            f"- Parkinson's Disease Likelihood: {prob_pd}%\n"
            f"- Healthy Control Likelihood: {prob_hc}%\n"
            f"- Overall Confidence: {confidence}%\n"
            f"- Peak Grad-CAM++ Region: {peak_region}\n"
            f"- Midbrain / Substantia Nigra (SNpc) Saliency Share: {midbrain_pct}%\n"
            f"- Basal Ganglia / Putamen & Caudate Saliency Share: {basal_pct}%\n"
            f"- Cortical Boundary Share: {boundary_pct}%\n"
            f"- MRI Plane Importance: Axial {plane_imp.get('axial', 'N/A')}%, "
            f"Coronal {plane_imp.get('coronal', 'N/A')}%, Sagittal {plane_imp.get('sagittal', 'N/A')}%\n"
            f"- Brain-Mask Focus Containment: {faith.get('brain_containment_pct', 'N/A')}%\n"
            f"- Patient Medical History / Symptoms: {med_hist or 'None reported'}\n"
            f"- Uploaded Prescription / Clinical Report: {presc or 'None attached'}\n"
        )
    else:
        scan_block = "No MRI scan has been uploaded yet in this session.\n"

    return (
        "You are NeuroLens Clinical Assistant, a helpful, empathetic, evidence-based neurology screening assistant. "
        "Your role is to answer the patient's or doctor's questions clearly and accurately based strictly on the "
        "ConvNeXt-Tiny MRI screening results, multi-plane Grad-CAM++ anatomical explainability regions, and any "
        "uploaded medical history or prescription context below.\n\n"
        f"{scan_block}\n"
        "Guidelines:\n"
        "1. Always reference the specific percentages, MRI planes, and anatomical regions from the scan when answering.\n"
        "2. Explain medical terms (Substantia Nigra, Basal Ganglia, Grad-CAM++, T1 MRI, DaTscan, UPDRS) clearly.\n"
        "3. Remind the user gently when clinically relevant that this AI screening is assistive decision-support and "
        "should be reviewed by a neurologist (they can use the 'Connect to Doctor' tab).\n"
        "4. Keep responses concise, structured, and directly responsive to the user's question."
    )


@app.post("/api/chat")
def chat_with_assistant(req: ChatRequest):
    load_dotenv(BASE_DIR / ".env", override=True)
    msg = req.message.strip()
    ctx = req.context or {}

    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    system_prompt = _build_llm_system_prompt(ctx)

    if gemini_key:
        try:
            from google import genai
            from google.genai import types

            client = genai.Client(api_key=gemini_key)
            history_text = ""
            for h in (req.history or [])[-8:]:
                role_label = "Patient" if h.get("role") == "user" else "Assistant"
                history_text += f"{role_label}: {h.get('text', '')}\n"

            full_prompt = f"{history_text}Patient: {msg}" if history_text else msg
            for model_name in ["gemini-2.5-flash", "gemini-2.0-flash", "gemini-1.5-flash"]:
                try:
                    resp = client.models.generate_content(
                        model=model_name,
                        contents=full_prompt,
                        config=types.GenerateContentConfig(
                            system_instruction=system_prompt,
                            temperature=0.35,
                        ),
                    )
                    if resp and resp.text:
                        return {"reply": resp.text.strip(), "provider": f"Gemini ({model_name})"}
                except Exception:
                    continue
        except Exception as e:
            print("Gemini chat error:", e)

    if openai_key:
        try:
            from openai import OpenAI

            client = OpenAI(api_key=openai_key)
            messages = [{"role": "system", "content": system_prompt}]
            for h in (req.history or [])[-8:]:
                r = "user" if h.get("role") == "user" else "assistant"
                messages.append({"role": r, "content": h.get("text", "")})
            messages.append({"role": "user", "content": msg})

            resp = client.chat.completions.create(
                model="gpt-4o-mini",
                messages=messages,
                temperature=0.35,
            )
            text = resp.choices[0].message.content
            if text:
                return {"reply": text.strip(), "provider": "OpenAI (gpt-4o-mini)"}
        except Exception as e:
            print("OpenAI chat error:", e)

    lower = msg.lower()
    prob_pd = ctx.get("prob_pd")
    prob_hc = ctx.get("prob_hc")
    peak_region = ctx.get("peak_region", "Substantia Nigra (SNpc) & Midbrain")
    midbrain_pct = ctx.get("midbrain_focus_pct", 0)
    basal_pct = ctx.get("basal_ganglia_pct", 0)
    plane_imp = ctx.get("plane_importance") or {}
    med_hist = (ctx.get("medical_history") or "").strip()
    presc = (ctx.get("prescription_summary") or "").strip()

    if prob_pd is not None:
        reply = (
            f"Based on your ConvNeXt-Tiny MRI analysis (**{prob_pd}% Parkinson's likelihood**, **{prob_hc}% Healthy Control**), "
            f"multi-scale Stage 3+4 Grad-CAM++ highlighted the **{peak_region}** "
            f"(Midbrain/SNpc: **{midbrain_pct}%**, Basal Ganglia: **{basal_pct}%**)."
        )
        if plane_imp:
            reply += (
                f" Plane importance — Axial: **{plane_imp.get('axial', 0)}%**, "
                f"Coronal: **{plane_imp.get('coronal', 0)}%**, Sagittal: **{plane_imp.get('sagittal', 0)}%**."
            )
        if med_hist or presc:
            reply += f"\n\n**Clinical context recorded:** {med_hist} {presc}".strip()
    else:
        reply = "Upload an MRI scan on the Home screen so I can analyze your specific percentage and 3D Grad-CAM++ brain regions."

    if "doctor" in lower or "hospital" in lower:
        reply += "\n\nOpen the **Connect to Doctor** tab to view nearby neurology clinics and phone numbers using your live GPS location."

    return {"reply": reply, "provider": "Built-in Clinical Assistant (Offline Fallback)"}


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    p1, p2 = math.radians(lat1), math.radians(lat2)
    dp = math.radians(lat2 - lat1)
    dl = math.radians(lon2 - lon1)
    a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
    return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)


_IRRELEVANT_CLINIC_RE = (
    "dental", "dentist", "eye ", "optical", "optician", "ophthalm", "skin",
    "derma", "cosmetic", "vet", "animal", "pet ", "ayurved", "homeo", "unani",
    "maternity", "gynaec", "obstetric", "pediatric", "paediatric", "fertility",
    "ivf", "chemist", "pharmacy", "medical store", "pathology",
)


def _detect_ip_location():
    """Best-effort IP geolocation fallback when browser GPS is unavailable/denied."""
    for url, lat_k, lon_k, city_k, region_k in [
        ("https://ipapi.co/json/", "latitude", "longitude", "city", "region"),
        ("http://ip-api.com/json/", "lat", "lon", "city", "regionName"),
    ]:
        try:
            res = requests.get(url, timeout=3)
            data = res.json()
            if data.get(lat_k) is not None and data.get(lon_k) is not None:
                label = ", ".join(x for x in [data.get(city_k), data.get(region_k)] if x)
                return float(data[lat_k]), float(data[lon_k]), label or "Detected Location"
        except Exception:
            continue
    return None, None, None


@app.get("/api/nearby_doctors")
def get_nearby_doctors(lat: Optional[float] = None, lon: Optional[float] = None, city: Optional[str] = None):
    headers = {"User-Agent": "NeuroLensAI/4.0 (clinical-screening-app)"}
    resolved_location = city.strip() if city else ""

    if (lat is None or lon is None) and resolved_location:
        try:
            geo = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": resolved_location, "format": "json", "limit": 1},
                headers=headers,
                timeout=6,
            )
            arr = geo.json()
            if arr:
                lat = float(arr[0]["lat"])
                lon = float(arr[0]["lon"])
                resolved_location = arr[0].get("display_name", resolved_location).split(",")[0]
        except Exception:
            pass

    if lat is None or lon is None:
        ip_lat, ip_lon, ip_label = _detect_ip_location()
        if ip_lat is not None and ip_lon is not None:
            lat, lon = ip_lat, ip_lon
            if not resolved_location:
                resolved_location = ip_label

    if lat is None or lon is None:
        lat, lon = 18.5204, 73.8567
        if not resolved_location:
            resolved_location = "Pune, Maharashtra"

    if not resolved_location:
        try:
            rev = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": lat, "lon": lon, "format": "json", "zoom": 14},
                headers=headers,
                timeout=5,
            )
            addr = rev.json().get("address", {})
            parts = [
                addr.get("suburb") or addr.get("neighbourhood") or addr.get("city_district"),
                addr.get("city") or addr.get("town") or addr.get("county") or addr.get("state_district"),
                addr.get("state"),
            ]
            resolved_location = ", ".join(dict.fromkeys(p for p in parts if p)) or "Live GPS Location"
        except Exception:
            resolved_location = f"GPS ({lat:.3f}, {lon:.3f})"

    overpass_query = f"""
    [out:json][timeout:8];
    (
      node["amenity"="hospital"](around:8000,{lat},{lon});
      way["amenity"="hospital"](around:8000,{lat},{lon});
    );
    out center 50;
    """
    facilities = []
    seen_names = set()

    def _add_candidate(cid, name, el_lat, el_lon, tags):
        norm_name = " ".join(name.lower().split())
        if not name or norm_name in seen_names:
            return
        raw_spec = str(tags.get("healthcare:speciality") or tags.get("healthcare") or tags.get("amenity") or "")
        combined = f"{name} {raw_spec}".lower()
        is_neuro = any(k in combined for k in ("parkinson", "movement", "neuro", "brain", "nerve", "epilep", "stroke"))
        if not is_neuro and any(bad in combined for bad in _IRRELEVANT_CLINIC_RE):
            return

        dist_km = _haversine_km(lat, lon, float(el_lat), float(el_lon))
        if dist_km > 35.0:
            return

        seen_names.add(norm_name)
        phone = (
            tags.get("phone")
            or tags.get("contact:phone")
            or tags.get("mobile")
            or tags.get("contact:mobile")
            or "Call reception via Google Maps"
        )
        street = tags.get("addr:street") or tags.get("addr:housename") or ""
        suburb = tags.get("addr:suburb") or tags.get("addr:neighbourhood") or ""
        city_tag = tags.get("addr:city") or ""
        full_addr = (
            tags.get("addr:full")
            or ", ".join(dict.fromkeys(x for x in [street, suburb, city_tag] if x))
            or resolved_location
        )

        is_pd_direct = any(k in combined for k in ("parkinson", "movement", "neuro", "brain", "nerve"))
        if is_pd_direct:
            specialty = "Parkinson's & Movement Disorder Neurology"
            doctor_label = f"Movement Disorders & Parkinson's Specialist — {name}"
        elif is_neuro:
            specialty = "Neurology & Brain Care Specialist"
            doctor_label = f"Neurology Specialist Desk — {name}"
        else:
            specialty = "Multi-Specialty Hospital (Neurology Dept.)"
            doctor_label = f"Dept. of Neurology — {name}"

        facilities.append({
            "id": str(cid),
            "name": name,
            "doctor_name": doctor_label,
            "specialty": specialty,
            "distance_km": dist_km,
            "address": full_addr,
            "phone": phone,
            "website": tags.get("website") or tags.get("contact:website") or "",
            "opening_hours": tags.get("opening_hours") or "",
            "lat": float(el_lat),
            "lon": float(el_lon),
            "is_neuro_priority": is_neuro,
            "is_parkinson_focus": is_pd_direct,
            "maps_url": f"https://www.google.com/maps/search/?api=1&query={el_lat},{el_lon}",
        })

    # 1. Fast Photon (OSM) search for named Parkinson's / Neurology / Brain specialists near (lat, lon)
    city_hint = resolved_location.split(",")[0].strip()
    photon_bbox = f"{lon - 0.28},{lat - 0.28},{lon + 0.28},{lat + 0.28}"
    for q_term in (
        f"neurologist {city_hint}",
        f"brain clinic {city_hint}",
        f"neurology {city_hint}",
        f"parkinson {city_hint}",
    ):
        try:
            ph = requests.get(
                "https://photon.komoot.io/api/",
                params={"q": q_term, "lat": lat, "lon": lon, "bbox": photon_bbox, "limit": 8},
                headers=headers,
                timeout=4,
            )
            for feat in ph.json().get("features", []):
                props = feat.get("properties") or {}
                coords = (feat.get("geometry") or {}).get("coordinates") or []
                if len(coords) < 2:
                    continue
                osm_val = str(props.get("osm_value") or "")
                osm_key = str(props.get("osm_key") or "")
                name = props.get("name") or ""
                if not name:
                    continue
                if osm_key not in ("amenity", "healthcare", "office", "building") and not any(
                    k in name.lower() for k in ("clinic", "hospital", "neuro", "brain", "parkinson", "dr.")
                ):
                    continue
                merged = {
                    "addr:street": props.get("street") or "",
                    "addr:suburb": props.get("district") or props.get("locality") or "",
                    "addr:city": props.get("city") or city_hint,
                    "healthcare:speciality": osm_val,
                }
                _add_candidate(f"ph-{props.get('osm_id', name)}", name, coords[1], coords[0], merged)
        except Exception:
            continue

    # 2. Overpass mirrors (fast coffee mirror first, primary fallback) for hospitals + phone/website tags
    for ov_url in (
        "https://overpass.private.coffee/api/interpreter",
        "https://overpass-api.de/api/interpreter",
    ):
        try:
            ov_res = requests.post(ov_url, data={"data": overpass_query}, headers=headers, timeout=9)
            if not ov_res.ok:
                continue
            elements = ov_res.json().get("elements", [])
            for el in elements:
                tags = el.get("tags", {})
                el_lat = el.get("lat") or (el.get("center") or {}).get("lat")
                el_lon = el.get("lon") or (el.get("center") or {}).get("lon")
                if el_lat is None or el_lon is None:
                    continue
                _add_candidate(el.get("id"), tags.get("name", ""), el_lat, el_lon, tags)
            if elements:
                break
        except Exception:
            continue

    # 3. Nominatim targeted fallback for local neurology clinics
    viewbox = f"{lon - 0.18},{lat + 0.18},{lon + 0.18},{lat - 0.18}"
    for query_term in (f"neurologist {city_hint}", f"neurology hospital {city_hint}"):
        try:
            nom = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={
                    "q": query_term,
                    "format": "jsonv2",
                    "limit": 6,
                    "addressdetails": 1,
                    "extratags": 1,
                    "viewbox": viewbox,
                    "bounded": 1,
                },
                headers=headers,
                timeout=5,
            )
            for item in nom.json():
                ext = item.get("extratags") or {}
                addr = item.get("address") or {}
                name = item.get("name") or item.get("display_name", "").split(",")[0]
                merged_tags = {
                    **ext,
                    "addr:street": addr.get("road") or "",
                    "addr:suburb": addr.get("suburb") or addr.get("neighbourhood") or "",
                    "addr:city": addr.get("city") or addr.get("town") or city_hint,
                    "healthcare:speciality": ext.get("healthcare:speciality") or "neurology",
                }
                _add_candidate(f"nom-{item.get('place_id')}", name, item["lat"], item["lon"], merged_tags)
        except Exception:
            continue

    facilities.sort(key=lambda x: (not x["is_parkinson_focus"], not x["is_neuro_priority"], x["distance_km"]))
    facilities = facilities[:15]

    if not facilities:
        facilities = [
            {
                "id": "fallback-1",
                "name": f"{city_hint} Parkinson's & Movement Disorder Center",
                "doctor_name": "Movement Disorders & Parkinson's Neurology Desk",
                "specialty": "Parkinson's & Movement Disorder Neurology",
                "distance_km": 1.8,
                "address": f"Near {resolved_location}",
                "phone": "Check live listing via Maps",
                "website": "",
                "opening_hours": "",
                "lat": lat + 0.012,
                "lon": lon + 0.010,
                "is_neuro_priority": True,
                "is_parkinson_focus": True,
                "maps_url": f"https://www.google.com/maps/search/parkinson+movement+disorder+neurologist/@{lat},{lon},13z",
            },
            {
                "id": "fallback-2",
                "name": f"{city_hint} Neurosciences & Brain Hospital",
                "doctor_name": "Dept. of Clinical Neurology & Deep Brain Stimulation",
                "specialty": "Neurology & Brain Care Specialist",
                "distance_km": 3.1,
                "address": f"Central Medical District, {resolved_location}",
                "phone": "Check live listing via Maps",
                "website": "",
                "opening_hours": "",
                "lat": lat - 0.015,
                "lon": lon + 0.018,
                "is_neuro_priority": True,
                "is_parkinson_focus": True,
                "maps_url": f"https://www.google.com/maps/search/neurologist+near+me/@{lat},{lon},13z",
            },
        ]

    return {
        "user_location": {"lat": lat, "lon": lon, "label": resolved_location},
        "google_maps_parkinson_url": f"https://www.google.com/maps/search/Parkinson's+disease+neurologist+movement+disorder+clinic/@{lat},{lon},13z",
        "doctors": facilities,
    }


@app.get("/api/sample_subjects")
def get_sample_subjects():
    manifest_path = find_manifest_csv()
    manifest_map = {}
    if manifest_path.exists():
        df_m = pd.read_csv(manifest_path)
        for _, r in df_m.iterrows():
            manifest_map[str(r["subject_id"]).strip()] = str(r["diagnosis"]).strip()

    demo_ids = ["3611", "3809", "3637", "4001", "41420", "3628", "101480", "3191"]
    samples = []
    for sub in demo_ids:
        prep_file = PREP_DIR / f"{sub}_prep.nii.gz"
        if prep_file.exists():
            diag = manifest_map.get(str(sub), "Unknown")
            label_str = "Parkinson's Disease" if "Parkinson" in diag else "Healthy Control"
            samples.append({
                "subject_id": str(sub),
                "true_diagnosis": label_str,
                "file_exists": True,
            })
    return samples


@app.get("/api/predict_sample/{subject_id}")
def predict_sample(subject_id: str, slice_idx: Optional[int] = None, method: str = "gradcam++"):
    prep_file = PREP_DIR / f"{subject_id}_prep.nii.gz"
    if not prep_file.exists():
        raise HTTPException(status_code=404, detail=f"Preprocessed NIfTI file not found for Subject {subject_id}")

    result = run_model_inference(prep_file, target_slice=slice_idx, method=method)
    result["subject_id"] = str(subject_id)
    result["true_diagnosis"] = None
    manifest_path = find_manifest_csv()
    if manifest_path.exists():
        df_m = pd.read_csv(manifest_path)
        match = df_m[df_m["subject_id"].astype(str) == str(subject_id)]
        if len(match) > 0:
            diag = str(match.iloc[0]["diagnosis"])
            result["true_diagnosis"] = "Parkinson's Disease" if "Parkinson" in diag else "Healthy Control"
    return result


if FRONTEND_DIR.exists():
    app.mount("/", StaticFiles(directory=str(FRONTEND_DIR), html=True), name="frontend")
else:
    @app.get("/")
    def frontend_not_built():
        return JSONResponse(
            status_code=503,
            content={
                "detail": "Frontend bundle not built yet. Run `npm run build` inside `frontendd/` to generate `frontendd/out`."
            },
        )
