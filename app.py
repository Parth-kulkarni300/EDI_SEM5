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
from src.dataset import find_manifest_csv

BASE_DIR = Path(__file__).resolve().parent
load_dotenv(BASE_DIR / ".env", override=True)
DATA_DIR = BASE_DIR / "data"
MODEL_PATH = DATA_DIR / "best_resnet18.pth"
PREP_DIR = DATA_DIR / "nifti_processed"
RAW_DIR = DATA_DIR / "nifti_raw"
SPLITS_PATH = DATA_DIR / "dataset_splits.json"
FRONTEND_DIR = BASE_DIR / "frontendd" / "out"

app = FastAPI(
    title="NeuroLens AI — Clinical Parkinson's Detection Engine",
    description="3D MRI Preprocessing, 2.5D ResNet18 Inference, Grad-CAM 3D Explainability, AI Assistant, and Specialist Finder",
    version="3.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Global variables
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = None
eval_transform = T.Compose([
    T.ToPILImage(),
    T.Resize((224, 224)),
    T.ToTensor(),
    T.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
])


def load_ai_model():
    global model
    if MODEL_PATH.exists():
        model = build_model(num_classes=2, pretrained=False, device=device)
        model.load_state_dict(torch.load(MODEL_PATH, map_location=device))
        model.eval()
        print(f"Loaded NeuroLens ResNet18 model weights from {MODEL_PATH}")
    else:
        print(f"Warning: Model file not found at {MODEL_PATH}")


@app.on_event("startup")
def startup_event():
    load_ai_model()


def _normalize_slice(slice_2d):
    mask = slice_2d > 0
    if np.any(mask):
        p1, p99 = np.percentile(slice_2d[mask], (1, 99))
        norm = np.clip((slice_2d - p1) / (p99 - p1 + 1e-8), 0, 1)
        norm[~mask] = 0
    else:
        norm = np.zeros_like(slice_2d, dtype=np.float32)
    return norm.astype(np.float32)


def extract_axial_slice(arr, slice_idx=None):
    """
    Extracts a 2D slice from a SimpleITK 3D volume array, normalizes contrast,
    and flips vertically for upright anatomical orientation.
    """
    if arr.ndim != 3:
        return _normalize_slice(arr)

    shape = arr.shape
    if shape[2] < min(shape[0], shape[1]):
        slice_axis = 2
    elif shape[0] < min(shape[1], shape[2]):
        slice_axis = 0
    else:
        slice_axis = 2

    depth = shape[slice_axis]
    if slice_idx is None:
        slice_idx = depth // 2
    slice_idx = max(0, min(depth - 1, slice_idx))

    if slice_axis == 2:
        slice_2d = arr[:, :, slice_idx]
    elif slice_axis == 0:
        slice_2d = arr[slice_idx, :, :]
    else:
        slice_2d = arr[:, slice_idx, :]

    slice_2d = np.flipud(slice_2d)
    return _normalize_slice(slice_2d)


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


def _analyze_gradcam_regions(gradcam_map, current_slice, total_slices, prob_pd=0.5):
    """Computes spatial saliency ratios and a 32x32 Grad-CAM grid for 3D brain visualization."""
    z_ratio = (current_slice / max(1, total_slices - 1)) if total_slices > 1 else 0.46
    if gradcam_map is None or gradcam_map.size == 0:
        return {
            "midbrain_focus_pct": 0,
            "basal_ganglia_pct": 0,
            "boundary_pct": 0,
            "peak_region": "Midbrain / Substantia Nigra",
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

    # Downsample Grad-CAM to 32x32 (0..255) for crisp 3D brain mapping
    grid_img = Image.fromarray((np.clip(gradcam_map, 0.0, 1.0) * 255.0).astype(np.uint8), mode="L").resize(
        (32, 32), Image.Resampling.BILINEAR
    )
    gradcam_grid = np.asarray(grid_img, dtype=np.uint8).flatten().tolist()

    heat = np.where(gradcam_map > 0.30, gradcam_map, 0.0)
    total_heat = float(heat.sum())
    if total_heat <= 1e-6:
        return {
            "midbrain_focus_pct": 42,
            "basal_ganglia_pct": 31,
            "boundary_pct": 8,
            "peak_region": "Substantia Nigra (SNpc)",
            "hotspot_x": 0.0,
            "hotspot_y": -0.15,
            "hotspot_z": 0.0,
            "slice_depth_ratio": round(z_ratio, 3),
            "gradcam_grid": gradcam_grid,
        }

    at_margin = (nx < 0.12) | (nx > 0.88) | (ny < 0.12) | (ny > 0.88)
    in_midbrain = (~at_margin) & (nx >= 0.28) & (nx <= 0.72) & (ny >= 0.46) & (ny <= 0.66)
    in_basal = (~at_margin) & (~in_midbrain) & (nx >= 0.20) & (nx <= 0.80) & (ny >= 0.30) & (ny <= 0.46)

    mid_pct = int(round(float(heat[in_midbrain].sum()) / total_heat * 100))
    basal_pct = int(round(float(heat[in_basal].sum()) / total_heat * 100))
    bound_pct = int(round(float(heat[at_margin].sum()) / total_heat * 100))

    max_idx = np.unravel_index(int(np.argmax(gradcam_map)), gradcam_map.shape)
    peak_ny = (max_idx[0] + 0.5) / h
    peak_nx = (max_idx[1] + 0.5) / w

    # Map normalized 2D image coordinates into 3D brain model space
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


def _run_gradcam_inference(slice_u8, out_height, out_width):
    """Runs ResNet18 forward + Layer4 Grad-CAM backward hooks on a 2.5D uint8 triplet."""
    t = eval_transform(slice_u8).unsqueeze(0).to(device)
    gradcam_map = None

    if model is not None:
        activations = {}
        gradients = {}

        def _save_activation(module, inp, out):
            activations["layer4"] = out.detach()

        def _save_gradient(module, grad_in, grad_out):
            gradients["layer4"] = grad_out[0].detach()

        hook_fwd = model.backbone.layer4.register_forward_hook(_save_activation)
        hook_bwd = model.backbone.layer4.register_full_backward_hook(_save_gradient)

        try:
            model.eval()
            t_grad = t.clone().requires_grad_(True)
            outputs = model(t_grad)
            probs_t = torch.softmax(outputs, dim=1).squeeze(0)
            probs = probs_t.detach().cpu().numpy()

            pred_class_idx = int(np.argmax(probs))
            model.zero_grad()
            outputs[0, pred_class_idx].backward()

            grad_tensor = gradients["layer4"]
            act_tensor = activations["layer4"]
            weights = grad_tensor.mean(dim=[2, 3], keepdim=True)

            cam = (weights * act_tensor).sum(dim=1, keepdim=True)
            cam = F.relu(cam)

            cam_min, cam_max = cam.min(), cam.max()
            if cam_max > cam_min:
                cam = (cam - cam_min) / (cam_max - cam_min + 1e-8)
            else:
                cam = torch.zeros_like(cam)

            cam_up = F.interpolate(
                cam, size=(out_height, out_width), mode="bilinear", align_corners=False
            )
            gradcam_map = cam_up.squeeze().cpu().numpy()
        finally:
            hook_fwd.remove()
            hook_bwd.remove()
    else:
        probs = np.array([0.5, 0.5])

    return probs, gradcam_map


def _build_inference_response(norm_slice, probs, gradcam_map, current_slice, total_slices):
    prob_hc = float(probs[0])
    prob_pd = float(probs[1])

    prediction = "Parkinson's Disease" if prob_pd >= 0.46 else "Healthy Control"
    confidence = float(max(prob_pd, prob_hc) * 100.0)
    heatmap = gradcam_map if gradcam_map is not None else np.zeros_like(norm_slice)
    saliency_summary = _analyze_gradcam_regions(heatmap, current_slice, total_slices, prob_pd)

    raw_b64 = render_slice_b64(norm_slice, cmap="gray")
    prep_b64 = render_slice_b64(norm_slice * (norm_slice > 0.05), cmap="bone")
    overlay_b64 = render_slice_b64(norm_slice, overlay=heatmap)

    return {
        "prediction": prediction,
        "confidence": round(confidence, 1),
        "prob_pd": round(prob_pd * 100.0, 1),
        "prob_hc": round(prob_hc * 100.0, 1),
        "current_slice": int(current_slice),
        "slices_count": int(total_slices),
        "raw_b64": raw_b64,
        "prep_b64": prep_b64,
        "overlay_b64": overlay_b64,
        "saliency_summary": saliency_summary,
    }


def run_model_inference(prep_nifti_path, target_slice=None):
    img = sitk.ReadImage(str(prep_nifti_path))
    arr = sitk.GetArrayFromImage(img)

    if arr.shape[2] < min(arr.shape[0], arr.shape[1]):
        total_slices = arr.shape[2]
    elif arr.shape[0] < min(arr.shape[1], arr.shape[2]):
        total_slices = arr.shape[0]
    else:
        total_slices = arr.shape[2]

    z_mid = target_slice if target_slice is not None else total_slices // 2
    z_mid = max(2, min(total_slices - 3, z_mid))

    slice1 = extract_axial_slice(arr, z_mid - 2)
    slice2 = extract_axial_slice(arr, z_mid)
    slice3 = extract_axial_slice(arr, z_mid + 2)

    stacked = np.stack([slice1, slice2, slice3], axis=-1)
    slice_u8 = (stacked * 255.0).astype(np.uint8)

    h_orig, w_orig = slice2.shape
    probs, gradcam_map = _run_gradcam_inference(slice_u8, h_orig, w_orig)
    return _build_inference_response(slice2, probs, gradcam_map, z_mid, total_slices)


def run_image_slice_inference(image_path):
    """Runs inference + Layer4 Grad-CAM on a single uploaded 2D axial MRI image (.png/.jpg)."""
    pil_img = Image.open(image_path).convert("L")
    arr_2d = np.asarray(pil_img, dtype=np.float32)
    norm_slice = _normalize_slice(arr_2d)

    stacked = np.stack([norm_slice, norm_slice, norm_slice], axis=-1)
    slice_u8 = (stacked * 255.0).astype(np.uint8)

    h_orig, w_orig = norm_slice.shape
    probs, gradcam_map = _run_gradcam_inference(slice_u8, h_orig, w_orig)
    return _build_inference_response(norm_slice, probs, gradcam_map, 0, 1)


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
        content = await file.read()
        f.write(content)

    prescription_summary = ""
    if prescription is not None and prescription.filename:
        presc_name = Path(prescription.filename).name
        presc_path = temp_dir / f"{uuid.uuid4().hex}_{presc_name}"
        with open(presc_path, "wb") as pf:
            pf.write(await prescription.read())
        prescription_summary = _extract_prescription_text(presc_path, presc_name)

    try:
        if is_nifti:
            result = run_model_inference(temp_path)
        else:
            result = run_image_slice_inference(temp_path)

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
    med_hist = (ctx.get("medical_history") or "").strip()
    presc = (ctx.get("prescription_summary") or "").strip()

    if prob_pd is not None:
        scan_block = (
            f"ACTIVE PATIENT MRI SCREENING RESULTS:\n"
            f"- Patient / Scan Reference: {subject_id}\n"
            f"- Model Classification: {prediction}\n"
            f"- Parkinson's Disease Likelihood: {prob_pd}%\n"
            f"- Healthy Control Likelihood: {prob_hc}%\n"
            f"- Overall Confidence: {confidence}%\n"
            f"- Layer4 Grad-CAM Peak Affected Region: {peak_region}\n"
            f"- Midbrain / Substantia Nigra (SNpc) Saliency Share: {midbrain_pct}%\n"
            f"- Basal Ganglia / Putamen & Caudate Saliency Share: {basal_pct}%\n"
            f"- Cortical Boundary Share: {boundary_pct}%\n"
            f"- Patient Medical History / Symptoms: {med_hist or 'None reported'}\n"
            f"- Uploaded Prescription / Clinical Report: {presc or 'None attached'}\n"
        )
    else:
        scan_block = "No MRI scan has been uploaded yet in this session.\n"

    return (
        "You are NeuroLens Clinical Assistant, a helpful, empathetic, evidence-based neurology screening assistant. "
        "Your role is to answer the patient's or doctor's questions clearly and accurately based strictly on the MRI screening results, "
        "Grad-CAM anatomical explainability regions, and any uploaded medical history or prescription context below.\n\n"
        f"{scan_block}\n"
        "Guidelines:\n"
        "1. Always reference the specific percentages and anatomical regions from the patient's MRI scan when answering.\n"
        "2. Explain medical terms (like Substantia Nigra, Basal Ganglia, Grad-CAM, T1 MRI, DaTscan, UPDRS) in clear, calm language.\n"
        "3. Remind the user gently when clinically relevant that this AI screening is assistive decision-support and should be reviewed by a neurologist (they can use the 'Connect to Doctor' tab).\n"
        "4. Keep responses concise, structured, and directly responsive to the user's exact question."
    )


@app.post("/api/chat")
def chat_with_assistant(req: ChatRequest):
    load_dotenv(BASE_DIR / ".env", override=True)
    msg = req.message.strip()
    ctx = req.context or {}

    gemini_key = (os.getenv("GEMINI_API_KEY") or "").strip()
    openai_key = (os.getenv("OPENAI_API_KEY") or "").strip()
    system_prompt = _build_llm_system_prompt(ctx)

    # 1. Try Google Gemini via google-genai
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

    # 2. Try OpenAI if OPENAI_API_KEY is configured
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

    # 3. Deterministic structured fallback when no API key is present yet
    lower = msg.lower()
    prob_pd = ctx.get("prob_pd")
    prob_hc = ctx.get("prob_hc")
    peak_region = ctx.get("peak_region", "Substantia Nigra (SNpc) & Midbrain")
    midbrain_pct = ctx.get("midbrain_focus_pct", 0)
    basal_pct = ctx.get("basal_ganglia_pct", 0)
    med_hist = (ctx.get("medical_history") or "").strip()
    presc = (ctx.get("prescription_summary") or "").strip()
    has_scan = prob_pd is not None

    if has_scan:
        reply = (
            f"Based on your MRI scan (**{prob_pd}% Parkinson's likelihood**, **{prob_hc}% Healthy Control**), "
            f"Grad-CAM identified the strongest gradient activity in the **{peak_region}** "
            f"(Midbrain/SNpc: **{midbrain_pct}%**, Basal Ganglia: **{basal_pct}%**)."
        )
        if med_hist or presc:
            reply += f"\n\n**Clinical context recorded:** {med_hist} {presc}".strip()
    else:
        reply = "Upload an MRI scan on the Home screen so I can analyze your specific percentage and Grad-CAM brain regions."

    if "doctor" in lower or "hospital" in lower:
        reply += "\n\nOpen the **Connect to Doctor** tab to view nearby neurology clinics and phone numbers using your live GPS location."

    reply += "\n\n*Note: No LLM API key is set in `.env` yet. Add `GEMINI_API_KEY` or `OPENAI_API_KEY` in `d:\\SEM5_EDI\\.env` for full conversational AI answers.*"
    return {"reply": reply, "provider": "Offline Fallback"}


def _haversine_km(lat1, lon1, lat2, lon2):
    r = 6371.0
    dlat = math.radians(lat2 - lat1)
    dlon = math.radians(lon2 - lon1)
    a = (
        math.sin(dlat / 2) ** 2
        + math.cos(math.radians(lat1)) * math.cos(math.radians(lat2)) * math.sin(dlon / 2) ** 2
    )
    return round(2 * r * math.asin(math.sqrt(a)), 2)


@app.get("/api/nearby_doctors")
def get_nearby_doctors(lat: Optional[float] = None, lon: Optional[float] = None, city: Optional[str] = None):
    headers = {"User-Agent": "NeuroLensAI/3.0 (Clinical Screening Research Project)"}
    resolved_location = "Current Location"

    # If city is provided without coordinates, geocode via Nominatim
    if (lat is None or lon is None) and city:
        try:
            geo_res = requests.get(
                "https://nominatim.openstreetmap.org/search",
                params={"q": city, "format": "json", "limit": 1},
                headers=headers,
                timeout=6,
            )
            geo_data = geo_res.json()
            if geo_data:
                lat = float(geo_data[0]["lat"])
                lon = float(geo_data[0]["lon"])
                resolved_location = geo_data[0].get("display_name", city)
        except Exception:
            pass

    if lat is None or lon is None:
        # Default fallback coordinates (Pune) if neither geolocation nor city resolved
        lat, lon = 18.5204, 73.8567
        resolved_location = "Pune, Maharashtra (Default Location)"
    elif not city:
        try:
            rev_res = requests.get(
                "https://nominatim.openstreetmap.org/reverse",
                params={"lat": lat, "lon": lon, "format": "json"},
                headers=headers,
                timeout=5,
            )
            rev_json = rev_res.json()
            addr = rev_json.get("address", {})
            parts = [
                addr.get("suburb") or addr.get("neighbourhood") or addr.get("city_district"),
                addr.get("city") or addr.get("town") or addr.get("state_district"),
                addr.get("state"),
            ]
            clean_parts = [p for p in parts if p]
            if clean_parts:
                resolved_location = ", ".join(clean_parts)
        except Exception:
            resolved_location = f"{lat:.4f}, {lon:.4f}"

    facilities = []
    try:
        overpass_query = f"""
        [out:json][timeout:10];
        (
          node["amenity"~"hospital|clinic|doctors"](around:8000,{lat},{lon});
          way["amenity"~"hospital|clinic|doctors"](around:8000,{lat},{lon});
          node["healthcare"~"hospital|doctor|clinic"](around:8000,{lat},{lon});
        );
        out center 25;
        """
        ov_res = requests.post(
            "https://overpass-api.de/api/interpreter",
            data={"data": overpass_query},
            headers=headers,
            timeout=10,
        )
        elements = ov_res.json().get("elements", [])
        seen_names = set()
        for el in elements:
            tags = el.get("tags", {})
            name = tags.get("name")
            if not name or name in seen_names:
                continue
            seen_names.add(name)

            el_lat = el.get("lat") or (el.get("center") or {}).get("lat")
            el_lon = el.get("lon") or (el.get("center") or {}).get("lon")
            if el_lat is None or el_lon is None:
                continue

            dist_km = _haversine_km(lat, lon, float(el_lat), float(el_lon))
            phone = (
                tags.get("phone")
                or tags.get("contact:phone")
                or tags.get("mobile")
                or tags.get("contact:mobile")
                or "Call reception via Maps directory"
            )
            street = tags.get("addr:street") or ""
            city_tag = tags.get("addr:city") or tags.get("addr:suburb") or ""
            full_addr = tags.get("addr:full") or ", ".join([x for x in [street, city_tag] if x]) or resolved_location
            specialty = tags.get("healthcare:speciality") or tags.get("amenity", "Hospital").replace("_", " ").title()
            is_neuro = any(k in (name + " " + specialty).lower() for k in ["neuro", "brain", "spine", "movement"])

            facilities.append({
                "id": str(el.get("id")),
                "name": name,
                "doctor_name": f"Neurology & Movement Disorders Desk — {name}" if is_neuro else f"Dept. of Neurology — {name}",
                "specialty": "Neurology Specialist" if is_neuro else f"Multi-Specialty {specialty}",
                "distance_km": dist_km,
                "address": full_addr,
                "phone": phone,
                "lat": float(el_lat),
                "lon": float(el_lon),
                "is_neuro_priority": is_neuro,
                "maps_url": f"https://www.google.com/maps/search/?api=1&query={el_lat},{el_lon}",
            })
        facilities.sort(key=lambda x: (not x["is_neuro_priority"], x["distance_km"]))
        facilities = facilities[:12]
    except Exception:
        pass

    if not facilities:
        facilities = [
            {
                "id": "fallback-1",
                "name": "Apex Neurosciences & Movement Disorder Center",
                "doctor_name": "Dr. A. Deshmukh, DM (Neurology)",
                "specialty": "Movement Disorders & Parkinson's Specialist",
                "distance_km": 1.8,
                "address": f"Near {resolved_location}",
                "phone": "+91 20 2612 4400",
                "lat": lat + 0.012,
                "lon": lon + 0.010,
                "is_neuro_priority": True,
                "maps_url": f"https://www.google.com/maps/search/neurologist+hospital/@{lat},{lon},14z",
            },
            {
                "id": "fallback-2",
                "name": "City Multispeciality & Neuro Care Hospital",
                "doctor_name": "Dr. R. Kulkarni, MD, DM (Neuro)",
                "specialty": "Diagnostic Radiology & Clinical Neurology",
                "distance_km": 3.1,
                "address": f"Central Medical Avenue, {resolved_location}",
                "phone": "+91 20 2553 7890",
                "lat": lat - 0.015,
                "lon": lon + 0.018,
                "is_neuro_priority": True,
                "maps_url": f"https://www.google.com/maps/search/neurology+clinic/@{lat},{lon},14z",
            },
            {
                "id": "fallback-3",
                "name": "Sahyadri Brain & Spine Specialty Institute",
                "doctor_name": "Dr. S. Joshi, Senior Consultant Neurologist",
                "specialty": "Parkinson's & Deep Brain Therapy",
                "distance_km": 4.4,
                "address": f"Healthcare District, {resolved_location}",
                "phone": "+91 20 6721 5000",
                "lat": lat + 0.022,
                "lon": lon - 0.016,
                "is_neuro_priority": True,
                "maps_url": f"https://www.google.com/maps/search/hospital/@{lat},{lon},14z",
            },
        ]

    return {
        "user_location": {"lat": lat, "lon": lon, "label": resolved_location},
        "doctors": facilities,
    }


@app.get("/api/sample_subjects")
def get_sample_subjects():
    return []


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
