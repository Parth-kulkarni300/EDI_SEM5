export type ApiMode = 'live' | 'demo'

export type DataSource = 'live' | 'demo' | 'fallback'

export type ConnectionSettings = {
  mode: ApiMode
  baseUrl: string
}

export type Diagnosis = 'PD' | 'HC'

export type XaiRegionKey = 'snpc' | 'basal' | 'boundary'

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

export type PlanePayload = {
  slice_idx: number
  total_slices: number
  weight_pct: number
  view_weight_pct: number
  containment_pct: number
  raw_b64: string
  prep_b64: string
  overlay_b64: string
  hc_overlay_b64?: string
}

export type PlaneImportance = {
  axial: number
  coronal: number
  sagittal: number
}

export type ViewWeightDetail = {
  label: string
  weight_pct: number
}

export type FaithfulnessMetrics = {
  brain_containment_pct?: number
  brain_containment_ratio?: number
  deletion_auc?: number
  insertion_auc?: number
  top20_deletion_drop?: number
  random20_deletion_drop?: number
  faithfulness_delta?: number
}

export type EnsembleMemberBreakdown = {
  arch: string
  weight_pct: number
  prob_pd_pct: number
  prob_hc_pct: number
  contribution_pd_pct: number
}

export type PredictionPayload = {
  subject_id: string
  prediction: string
  confidence: number
  prob_pd: number
  prob_hc: number
  threshold?: number
  current_slice: number
  slices_count: number
  true_diagnosis?: string | null
  raw_b64: string
  prep_b64: string
  overlay_b64: string
  axial_overlay_b64?: string
  coronal_overlay_b64?: string
  sagittal_overlay_b64?: string
  contrast_overlay_b64?: string
  planes?: Record<'axial' | 'coronal' | 'sagittal', PlanePayload>
  saliency_summary?: SaliencySummary
  plane_importance?: PlaneImportance
  view_weights?: ViewWeightDetail[]
  top_plane?: 'axial' | 'coronal' | 'sagittal'
  top_plane_label?: string
  xai_method?: string
  model_mode?: string
  model_status?: string
  model_description?: string
  attention_source?: string
  faithfulness?: FaithfulnessMetrics
  ensemble_breakdown?: EnsembleMemberBreakdown[] | null
  explanation_summary?: string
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
  threshold: number
  currentSlice: number
  slicesCount: number
  groundTruth: Diagnosis | null
  rawSrc: string
  prepSrc: string
  overlaySrc: string
  axialOverlaySrc: string | null
  coronalOverlaySrc: string | null
  sagittalOverlaySrc: string | null
  contrastOverlaySrc: string | null
  planes: Partial<Record<'axial' | 'coronal' | 'sagittal', PlanePayload>> | null
  saliencySummary: SaliencySummary | null
  planeImportance: PlaneImportance | null
  viewWeights: ViewWeightDetail[]
  topPlane: 'axial' | 'coronal' | 'sagittal'
  topPlaneLabel: string
  xaiMethod: string
  modelMode: string
  modelStatus: string
  modelDescription: string
  attentionSource: string
  faithfulness: FaithfulnessMetrics | null
  ensembleBreakdown: EnsembleMemberBreakdown[] | null
  explanationSummary: string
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
  website?: string
  opening_hours?: string
  lat: number
  lon: number
  is_neuro_priority: boolean
  is_parkinson_focus?: boolean
  maps_url: string
}

export type NearbyDoctorsResponse = {
  user_location: {
    lat: number
    lon: number
    label: string
  }
  google_maps_parkinson_url?: string
  doctors: NearbyDoctor[]
}
