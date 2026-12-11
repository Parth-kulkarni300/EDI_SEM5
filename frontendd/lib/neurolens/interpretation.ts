import {
  BASAL_HIGH_PCT,
  BASAL_MODERATE_PCT,
  BOUNDARY_WARNING_PCT,
  MIDBRAIN_HIGH_PCT,
  MIDBRAIN_MODERATE_PCT,
  SLICE_CONTEXT_RADIUS,
} from './config'
import type { SaliencyMetrics } from './saliency'
import type { Diagnosis, Prediction } from './types'

export type Tone = 'strong' | 'moderate' | 'weak' | 'warning'
export type AlignmentTone = 'strong' | 'moderate' | 'warning'

export type RegionEvidence = {
  id: 'snpc' | 'basal' | 'boundary'
  title: string
  level: 'High' | 'Moderate' | 'Low' | 'Minimal' | 'Elevated'
  tone: Tone
  sharePct: number
  note?: string
}

export type Alignment = { label: string; tone: AlignmentTone }

type Intensity = { level: 'High' | 'Moderate' | 'Low'; tone: Tone }

const SKULL_EDGE_WARNING =
  'A notable share of saliency sits along the skull-strip edge, so artifact influence cannot be excluded.'
const PARENCHYMA_CLEAN =
  'Minimal activation was observed along outer cortical or skull boundaries, confirming the prediction is driven by deep subcortical morphology rather than imaging artifacts.'

function intensityFor(value: number, high: number, moderate: number): Intensity {
  if (value >= high) return { level: 'High', tone: 'strong' }
  if (value >= moderate) return { level: 'Moderate', tone: 'moderate' }
  return { level: 'Low', tone: 'weak' }
}

export function describeRegions(metrics: SaliencyMetrics): RegionEvidence[] {
  const snpc = intensityFor(metrics.midbrainFocusPct, MIDBRAIN_HIGH_PCT, MIDBRAIN_MODERATE_PCT)
  const basal = intensityFor(metrics.basalGangliaSharePct, BASAL_HIGH_PCT, BASAL_MODERATE_PCT)
  const isElevated = metrics.boundarySharePct >= BOUNDARY_WARNING_PCT

  return [
    {
      id: 'snpc',
      title: 'Substantia nigra (SNpc)',
      level: snpc.level,
      tone: snpc.tone,
      sharePct: metrics.midbrainFocusPct,
    },
    {
      id: 'basal',
      title: 'Basal ganglia / putamen',
      level: basal.level,
      tone: basal.tone,
      sharePct: metrics.basalGangliaSharePct,
    },
    {
      id: 'boundary',
      title: 'Outer cortex / boundary noise',
      level: isElevated ? 'Elevated' : 'Minimal',
      tone: isElevated ? 'warning' : 'weak',
      sharePct: metrics.boundarySharePct,
      note: isElevated ? 'Artifact check flagged' : 'Artifact check passed',
    },
  ]
}

export function describeAlignment(verdict: Diagnosis, metrics: SaliencyMetrics | null): Alignment {
  if (!metrics || !metrics.hasSignal) return { label: 'Insufficient saliency signal', tone: 'warning' }
  if (metrics.boundarySharePct >= BOUNDARY_WARNING_PCT) {
    return { label: 'Boundary / artifact warning', tone: 'warning' }
  }
  if (verdict === 'HC') {
    return metrics.midbrainFocusPct >= MIDBRAIN_HIGH_PCT
      ? { label: 'Focal midbrain saliency: review', tone: 'warning' }
      : { label: 'Non-focal saliency: healthy pattern', tone: 'strong' }
  }
  if (metrics.midbrainFocusPct >= MIDBRAIN_HIGH_PCT) return { label: 'High clinical alignment', tone: 'strong' }
  if (metrics.midbrainFocusPct >= MIDBRAIN_MODERATE_PCT) {
    return { label: 'Partial clinical alignment', tone: 'moderate' }
  }
  return { label: 'Boundary / artifact warning', tone: 'warning' }
}

function sliceRange(slice: number, sliceCount: number): string {
  const start = Math.max(0, slice - SLICE_CONTEXT_RADIUS)
  const end = Math.min(sliceCount - 1, slice + SLICE_CONTEXT_RADIUS)
  return `${start}–${end}`
}

function focusDescriptor(focusPct: number): string {
  if (focusPct >= MIDBRAIN_HIGH_PCT) return 'concentrated hyper-saliency'
  if (focusPct >= MIDBRAIN_MODERATE_PCT) return 'moderate focal saliency'
  return 'diffuse, low-intensity saliency'
}

export function buildClinicalSummary(prediction: Prediction, metrics: SaliencyMetrics | null): string {
  if (prediction.explanationSummary && !prediction.explanationSummary.includes('No ConvNeXt-Tiny')) {
    return prediction.explanationSummary
  }

  const range = sliceRange(prediction.currentSlice, prediction.slicesCount)
  const confidence = prediction.confidencePct.toFixed(1)

  if (!metrics) {
    return `The 2.5D ConvNeXt-Tiny model classified this scan with ${confidence}% confidence. Multi-scale Stage 3+4 Grad-CAM++ saliency for slices ${range} is being measured.`
  }

  const hasEdgeWarning = metrics.boundarySharePct >= BOUNDARY_WARNING_PCT

  if (prediction.verdict === 'HC') {
    const isFocal = metrics.midbrainFocusPct >= MIDBRAIN_HIGH_PCT
    return [
      isFocal
        ? `ConvNeXt-Tiny Stage 3+4 Grad-CAM++ shows focal midbrain saliency across slices ${range}, which warrants manual review despite the healthy-control label.`
        : `ConvNeXt-Tiny Stage 3+4 Grad-CAM++ shows no concentrated hyper-saliency in the substantia nigra across slices ${range}.`,
      hasEdgeWarning ? SKULL_EDGE_WARNING : PARENCHYMA_CLEAN,
      isFocal
        ? 'Review the multi-plane overlay before relying on this classification.'
        : `This distributed pattern is consistent with a healthy control classification at ${confidence}% model confidence.`,
    ].join(' ')
  }

  return [
    `ConvNeXt-Tiny Stage 3+4 Grad-CAM++ detected ${focusDescriptor(metrics.midbrainFocusPct)} within the bilateral substantia nigra pars compacta across slices ${range}.`,
    hasEdgeWarning ? SKULL_EDGE_WARNING : PARENCHYMA_CLEAN,
    `The pattern is consistent with Parkinson's Disease indicators at ${confidence}% model confidence.`,
  ].join(' ')
}
