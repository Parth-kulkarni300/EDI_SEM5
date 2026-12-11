export type ApiMode = 'live' | 'demo'

export type DataSource = 'live' | 'demo' | 'fallback'

export type ConnectionSettings = {
  mode: ApiMode
  baseUrl: string
}

export type Diagnosis = 'PD' | 'HC'

export type PatientProfile = {
  name: string
  email: string
  age?: string
}

export type SaliencySummary = {
  midbrain_focus_pct: number
  basal_ganglia_pct: number
  boundary_pct: number
  peak_region: string
  hotspot_x: number
  hotspot_y: number
  hotspot_z: number
  slice_depth_ratio?: number
  gradcam_grid?: number[]
}

export type PredictionPayload = {
  subject_id: string
  prediction: string
  confidence: number
  prob_pd: number
  prob_hc: number
  current_slice: number
  slices_count: number
  true_diagnosis?: string | null
  raw_b64: string
  prep_b64: string
  overlay_b64: string
  saliency_summary?: SaliencySummary
  medical_history?: string
  prescription_summary?: string
}

export type LoadResult<T> = {
  data: T
  source: DataSource
}

export type Prediction = {
  subjectId: string
  verdict: Diagnosis
  confidencePct: number
  probPdPct: number
  probHcPct: number
  currentSlice: number
  slicesCount: number
  groundTruth: Diagnosis | null
  rawSrc: string
  prepSrc: string
  overlaySrc: string
  saliencySummary: SaliencySummary | null
  medicalHistory: string
  prescriptionSummary: string
  source: DataSource
}

export type ChatMessage = {
  id: string
  role: 'user' | 'assistant'
  text: string
  timestamp: string
}

export type NearbyDoctor = {
  id: string
  name: string
  doctor_name: string
  specialty: string
  distance_km: number
  address: string
  phone: string
  lat: number
  lon: number
  is_neuro_priority: boolean
  maps_url: string
}

export type NearbyDoctorsResponse = {
  user_location: {
    lat: number
    lon: number
    label: string
  }
  doctors: NearbyDoctor[]
}
