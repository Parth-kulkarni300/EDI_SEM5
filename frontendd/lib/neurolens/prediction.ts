import { DECISION_THRESHOLD } from './config'
import type { DataSource, Diagnosis, Prediction, PredictionPayload } from './types'

export function parseDiagnosis(raw: string): Diagnosis {
  return raw.toLowerCase().includes('parkinson') ? 'PD' : 'HC'
}

export function verdictFromProbability(probPdPct: number, threshold = DECISION_THRESHOLD): Diagnosis {
  return probPdPct / 100 >= threshold ? 'PD' : 'HC'
}

export function toPrediction(payload: PredictionPayload, source: DataSource): Prediction {
  const groundTruth = payload.true_diagnosis ? parseDiagnosis(payload.true_diagnosis) : null

  return {
    subjectId: String(payload.subject_id),
    verdict: parseDiagnosis(payload.prediction),
    confidencePct: payload.confidence,
    probPdPct: payload.prob_pd,
    probHcPct: payload.prob_hc,
    threshold: payload.threshold ?? DECISION_THRESHOLD,
    currentSlice: payload.current_slice,
    slicesCount: payload.slices_count,
    groundTruth,
    rawSrc: payload.raw_b64,
    prepSrc: payload.prep_b64,
    overlaySrc: payload.overlay_b64,
    axialOverlaySrc: payload.axial_overlay_b64 ?? payload.overlay_b64 ?? null,
    coronalOverlaySrc: payload.coronal_overlay_b64 ?? null,
    sagittalOverlaySrc: payload.sagittal_overlay_b64 ?? null,
    contrastOverlaySrc: payload.contrast_overlay_b64 ?? null,
    planes: payload.planes ?? null,
    saliencySummary: payload.saliency_summary ?? null,
    planeImportance: payload.plane_importance ?? null,
    viewWeights: payload.view_weights ?? [],
    topPlane: payload.top_plane ?? 'axial',
    topPlaneLabel: payload.top_plane_label ?? 'Axial',
    xaiMethod: payload.xai_method ?? 'GRADCAM++ (ConvNeXt-Tiny Stage 3 14x14 + Stage 4 7x7)',
    modelMode: payload.model_mode ?? 'convnext_tiny',
    modelStatus: payload.model_status ?? 'trained',
    modelDescription: payload.model_description ?? '2.5D ConvNeXt-Tiny',
    attentionSource: payload.attention_source ?? 'per_view_confidence',
    faithfulness: payload.faithfulness ?? null,
    ensembleBreakdown: payload.ensemble_breakdown ?? null,
    explanationSummary: payload.explanation_summary ?? '',
    medicalHistory: payload.medical_history ?? '',
    prescriptionSummary: payload.prescription_summary ?? '',
    source,
  }
}
