import { DECISION_THRESHOLD, DEFAULT_SLICE_COUNT } from './config'
import type { Diagnosis, PredictionPayload } from './types'

export const DEMO_IMAGES = {
  raw: '/demo/raw.png',
  prep: '/demo/prep.png',
  overlay: '/demo/overlay.png',
} as const

export function buildDemoUploadPayload(fileName: string, slice: number): PredictionPayload {
  const probPd = (hashText(fileName) % 81 + 10) / 100
  const verdict: Diagnosis = probPd >= DECISION_THRESHOLD ? 'PD' : 'HC'
  const probPdPct = Math.round(probPd * 1000) / 10
  const probHcPct = Math.round((1 - probPd) * 1000) / 10
  const midbrainPct = verdict === 'PD' ? 64 : 28
  const basalPct = verdict === 'PD' ? 25 : 22
  const boundaryPct = verdict === 'PD' ? 7 : 18
  return {
    subject_id: fileName,
    prediction: verdict === 'PD' ? "Parkinson's Disease" : 'Healthy Control',
    confidence: Math.max(probPdPct, probHcPct),
    prob_pd: probPdPct,
    prob_hc: probHcPct,
    threshold: DECISION_THRESHOLD,
    current_slice: Math.min(Math.max(slice, 0), DEFAULT_SLICE_COUNT - 1),
    slices_count: DEFAULT_SLICE_COUNT,
    true_diagnosis: null,
    raw_b64: DEMO_IMAGES.raw,
    prep_b64: DEMO_IMAGES.prep,
    overlay_b64: DEMO_IMAGES.overlay,
    axial_overlay_b64: DEMO_IMAGES.overlay,
    plane_importance: { axial: 44.2, coronal: 31.8, sagittal: 24.0 },
    top_plane: 'axial',
    top_plane_label: 'Axial',
    xai_method: 'GRADCAM++ (ConvNeXt-Tiny Stage 3 14x14 + Stage 4 7x7)',
    model_mode: 'convnext_demo',
    model_status: 'demo',
    faithfulness: {
      brain_containment_pct: 93.4,
      deletion_auc: 0.312,
      insertion_auc: 0.742,
      top20_deletion_drop: 0.245,
    },
    saliency_summary: {
      midbrain_focus_pct: midbrainPct,
      basal_ganglia_pct: basalPct,
      boundary_pct: boundaryPct,
      peak_region:
        verdict === 'PD' ? 'Substantia Nigra (SNpc) & Midbrain' : 'Basal Ganglia / Putamen & Caudate',
      hotspot_x: 0.14,
      hotspot_y: -0.1,
      hotspot_z: 0.08,
    },
    explanation_summary: `Demo ConvNeXt-Tiny multi-scale Grad-CAM++ focused ${midbrainPct}% in Substantia Nigra/Midbrain and ${basalPct}% in Basal Ganglia.`,
  }
}

function hashText(text: string): number {
  let hash = 0
  for (const character of text) {
    hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  }
  return hash
}
