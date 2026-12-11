export const DEFAULT_API_BASE_URL = 'http://127.0.0.1:8000'
export const DECISION_THRESHOLD = 0.5
export const DEFAULT_SLICE_COUNT = 256
export const DEFAULT_SLICE = 128
export const DEFAULT_DEMO_SUBJECT_ID = '3611'
export const SLICE_CONTEXT_RADIUS = 4

export const ACCEPTED_SCAN_EXTENSIONS = ['.nii', '.nii.gz', '.png', '.jpg', '.jpeg'] as const
export const ACCEPTED_SCAN_ACCEPT = ACCEPTED_SCAN_EXTENSIONS.join(',')

export function isAcceptedScanName(fileName: string): boolean {
  const normalized = fileName.toLowerCase()
  return ACCEPTED_SCAN_EXTENSIONS.some((extension) => normalized.endsWith(extension))
}

export const PIPELINE_STEPS = [
  'RAS Reorientation & 1.0mm Isotropic Resampling',
  'Otsu Binary Skull-Stripping & 9-View Ortho Extraction',
  '2.5D ConvNeXt-Tiny Inference & View-Attention',
  'Stage 3+4 Grad-CAM++ & 3D Brain Spatial Attribution',
] as const
export const PIPELINE_STEP_MS = 900
export const PIPELINE_IDLE = -1
export const PIPELINE_COMPLETE = PIPELINE_STEPS.length

export const SLICE_PRESETS = [
  { label: 'Basal Ganglia', position: 0.42 },
  { label: 'Midbrain / SNpc', position: 0.5 },
  { label: 'Superior', position: 0.8 },
] as const

export function presetSliceIndex(position: number, sliceCount: number): number {
  return Math.round(position * (sliceCount - 1))
}

export type RegionBox = { left: number; top: number; width: number; height: number }

export const ROI_BOX: RegionBox = { left: 0.28, top: 0.46, width: 0.44, height: 0.2 }
export const BASAL_GANGLIA_BOX: RegionBox = { left: 0.2, top: 0.3, width: 0.6, height: 0.16 }
export const BOUNDARY_MARGIN = 0.12

export const ANALYSIS_SIZE = 128
export const HEAT_FLOOR = 0.3
export const MIN_HOT_PIXELS = 12

export const MIDBRAIN_HIGH_PCT = 50
export const MIDBRAIN_MODERATE_PCT = 30
export const BASAL_HIGH_PCT = 30
export const BASAL_MODERATE_PCT = 15
export const BOUNDARY_WARNING_PCT = 20
