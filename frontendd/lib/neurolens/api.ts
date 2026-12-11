import { DEFAULT_SLICE } from './config'
import { buildDemoUploadPayload } from './demo-data'
import type {
  ChatMessage,
  ConnectionSettings,
  LoadResult,
  NearbyDoctorsResponse,
  Prediction,
  PredictionPayload,
} from './types'

const REQUEST_TIMEOUT_MS = 300000
const DEMO_UPLOAD_LATENCY_MS = 1600

function wait(milliseconds: number): Promise<void> {
  return new Promise((resolve) => {
    setTimeout(resolve, milliseconds)
  })
}

function buildUrl(baseUrl: string, path: string): string {
  return `${baseUrl.replace(/\/+$/, '')}${path}`
}

async function requestJson<T>(url: string, init?: RequestInit): Promise<T> {
  const response = await fetch(url, { ...init, signal: AbortSignal.timeout(REQUEST_TIMEOUT_MS) })
  if (!response.ok) {
    throw new Error(`The NeuroLens API responded with status ${response.status}.`)
  }
  return (await response.json()) as T
}

export type UploadScanInput = {
  mriFile: File
  patientName: string
  medicalHistory: string
  prescriptionFile: File | null
}

export async function uploadScan(
  settings: ConnectionSettings,
  input: UploadScanInput,
): Promise<LoadResult<PredictionPayload>> {
  if (settings.mode === 'demo') {
    await wait(DEMO_UPLOAD_LATENCY_MS)
    const demo = buildDemoUploadPayload(input.patientName || input.mriFile.name, DEFAULT_SLICE)
    return {
      data: {
        ...demo,
        medical_history: input.medicalHistory,
        prescription_summary: input.prescriptionFile ? `Attached report: ${input.prescriptionFile.name}` : '',
        saliency_summary: {
          midbrain_focus_pct: 68,
          basal_ganglia_pct: 22,
          boundary_pct: 6,
          peak_region: 'Substantia Nigra (SNpc) & Midbrain',
          hotspot_x: 0.14,
          hotspot_y: -0.1,
          hotspot_z: 0.08,
        },
      },
      source: 'demo',
    }
  }

  const body = new FormData()
  body.append('file', input.mriFile)
  body.append('patient_name', input.patientName)
  body.append('medical_history', input.medicalHistory)
  if (input.prescriptionFile) {
    body.append('prescription', input.prescriptionFile)
  }

  try {
    const data = await requestJson<PredictionPayload>(buildUrl(settings.baseUrl, '/api/predict_upload'), {
      method: 'POST',
      body,
    })
    return { data, source: 'live' }
  } catch (err) {
    if (err instanceof Error && err.name === 'TimeoutError') {
      throw new Error('MRI inference timed out while processing the 3D volume. Please try again.')
    }
    if (err instanceof Error && err.message.startsWith('The NeuroLens API responded')) {
      throw err
    }
    throw new Error(
      `Could not reach the NeuroLens API at ${settings.baseUrl}. Ensure the FastAPI server is running or switch to Demo Mode in Settings.`,
    )
  }
}

export async function fetchChatStatus(
  settings: ConnectionSettings,
): Promise<{ configured: boolean; provider: string }> {
  if (settings.mode === 'demo') {
    return { configured: false, provider: 'Demo Mode' }
  }
  try {
    return await requestJson<{ configured: boolean; provider: string }>(
      buildUrl(settings.baseUrl, '/api/chat_status'),
    )
  } catch {
    return { configured: false, provider: 'Offline Fallback' }
  }
}

export async function sendChatMessage(
  settings: ConnectionSettings,
  message: string,
  history: ChatMessage[],
  prediction: Prediction | null,
): Promise<{ reply: string; provider?: string }> {
  const context = prediction
    ? {
        subject_id: prediction.subjectId,
        prediction: prediction.verdict === 'PD' ? "Parkinson's Disease" : 'Healthy Control',
        prob_pd: prediction.probPdPct,
        prob_hc: prediction.probHcPct,
        confidence: prediction.confidencePct,
        medical_history: prediction.medicalHistory,
        prescription_summary: prediction.prescriptionSummary,
        peak_region: prediction.saliencySummary?.peak_region ?? 'Substantia Nigra (SNpc)',
        midbrain_focus_pct: prediction.saliencySummary?.midbrain_focus_pct ?? 0,
        basal_ganglia_pct: prediction.saliencySummary?.basal_ganglia_pct ?? 0,
        boundary_pct: prediction.saliencySummary?.boundary_pct ?? 0,
        plane_importance: prediction.planeImportance ?? undefined,
        faithfulness: prediction.faithfulness ?? undefined,
      }
    : {}

  if (settings.mode === 'demo') {
    await wait(450)
    if (prediction) {
      return {
        reply: `Your screening shows **${prediction.probPdPct}% Parkinson's likelihood** with primary Layer4 Grad-CAM focus in the **${prediction.saliencySummary?.peak_region ?? 'Substantia Nigra'}**.`,
        provider: 'Demo Mode',
      }
    }
    return {
      reply: 'Upload an MRI scan on the Home screen and I can walk you through the exact probability percentage and 3D Grad-CAM regions.',
      provider: 'Demo Mode',
    }
  }

  try {
    return await requestJson<{ reply: string; provider?: string }>(buildUrl(settings.baseUrl, '/api/chat'), {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({
        message,
        history: history.map((m) => ({ role: m.role, text: m.text })),
        context,
      }),
    })
  } catch {
    return {
      reply: 'Unable to reach the assistant server right now. Please ensure the NeuroLens backend is active.',
      provider: 'Error',
    }
  }
}

export async function fetchNearbyDoctors(
  settings: ConnectionSettings,
  params: { lat?: number; lon?: number; city?: string },
): Promise<NearbyDoctorsResponse> {
  const query = new URLSearchParams()
  if (params.lat !== undefined) query.set('lat', String(params.lat))
  if (params.lon !== undefined) query.set('lon', String(params.lon))
  if (params.city) query.set('city', params.city)

  if (settings.mode === 'demo') {
    await wait(500)
    const lat = params.lat ?? 18.5204
    const lon = params.lon ?? 73.8567
    return {
      user_location: { lat, lon, label: params.city || 'Pune, Maharashtra' },
      doctors: [
        {
          id: 'demo-1',
          name: 'Apex Neurosciences & Movement Center',
          doctor_name: 'Dr. A. Deshmukh, DM (Neurology)',
          specialty: "Parkinson's & Movement Disorder Specialist",
          distance_km: 1.6,
          address: 'FC Road Medical Plaza, Shivajinagar',
          phone: '+91 20 2553 4400',
          lat: lat + 0.011,
          lon: lon + 0.009,
          is_neuro_priority: true,
          maps_url: `https://www.google.com/maps/search/?api=1&query=${lat + 0.011},${lon + 0.009}`,
        },
      ],
    }
  }

  return await requestJson<NearbyDoctorsResponse>(
    buildUrl(settings.baseUrl, `/api/nearby_doctors?${query.toString()}`),
  )
}
