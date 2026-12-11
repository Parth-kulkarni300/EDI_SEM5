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
  return {
    subject_id: fileName,
    prediction: verdict === 'PD' ? "Parkinson's Disease" : 'Healthy Control',
    confidence: Math.max(probPdPct, probHcPct),
    prob_pd: probPdPct,
    prob_hc: probHcPct,
    current_slice: Math.min(Math.max(slice, 0), DEFAULT_SLICE_COUNT - 1),
    slices_count: DEFAULT_SLICE_COUNT,
    true_diagnosis: null,
    raw_b64: DEMO_IMAGES.raw,
    prep_b64: DEMO_IMAGES.prep,
    overlay_b64: DEMO_IMAGES.overlay,
  }
}

function hashText(text: string): number {
  let hash = 0
  for (const character of text) {
    hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  }
  return hash
}
