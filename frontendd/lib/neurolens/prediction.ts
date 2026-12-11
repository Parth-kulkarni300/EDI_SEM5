import { DECISION_THRESHOLD } from './config'
import type { DataSource, Diagnosis, Prediction, PredictionPayload } from './types'

export function parseDiagnosis(raw: string): Diagnosis {
  return raw.toLowerCase().includes('parkinson') ? 'PD' : 'HC'
}

export function verdictFromProbability(probPdPct: number): Diagnosis {
  return probPdPct / 100 >= DECISION_THRESHOLD ? 'PD' : 'HC'
}

export function toPrediction(payload: PredictionPayload, source: DataSource): Prediction {
  const groundTruth = payload.true_diagnosis ? parseDiagnosis(payload.true_diagnosis) : null

  return {
    subjectId: String(payload.subject_id),
    verdict: parseDiagnosis(payload.prediction),
    confidencePct: payload.confidence,
    probPdPct: payload.prob_pd,
    probHcPct: payload.prob_hc,
    currentSlice: payload.current_slice,
    slicesCount: payload.slices_count,
    groundTruth,
    rawSrc: payload.raw_b64,
    prepSrc: payload.prep_b64,
    overlaySrc: payload.overlay_b64,
    saliencySummary: payload.saliency_summary ?? null,
    medicalHistory: payload.medical_history ?? '',
    prescriptionSummary: payload.prescription_summary ?? '',
    source,
  }
}
