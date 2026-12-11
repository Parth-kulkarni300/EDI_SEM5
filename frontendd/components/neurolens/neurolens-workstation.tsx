'use client'

import { onAuthStateChanged, signOut } from 'firebase/auth'
import { type ReactNode, useEffect, useState } from 'react'
import { getFirebaseAuth } from '@/lib/firebase'
import { uploadScan } from '@/lib/neurolens/api'
import {
  DEFAULT_API_BASE_URL,
  DEFAULT_SLICE,
  PIPELINE_COMPLETE,
  PIPELINE_IDLE,
  PIPELINE_STEP_MS,
  PIPELINE_STEPS,
  isAcceptedScanName,
} from '@/lib/neurolens/config'
import { toPrediction } from '@/lib/neurolens/prediction'
import type { ApiMode, ConnectionSettings, PatientProfile, Prediction } from '@/lib/neurolens/types'
import { AuthView } from './auth-view'
import { ChatbotView } from './chatbot-view'
import { ConnectDoctorView } from './connect-doctor-view'
import { AnalysisActions, AnalysisEmptyState, DiagnosticAnalysisView } from './diagnostic-analysis-view'
import { HomeIntakeView } from './home-intake-view'
import { LandingView } from './landing-view'
import { SettingsView } from './settings-view'
import { type AppView, SidebarNav } from './sidebar-nav'
import { TopBar } from './top-bar'

type Stage = 'landing' | 'auth' | 'workspace'

const VIEW_HEADERS: Record<AppView, { title: string; subtitle: string }> = {
  upload: {
    title: 'Home & MRI Upload',
    subtitle: 'Upload brain MRI & previous medical prescriptions for explainable screening',
  },
  analysis: {
    title: '3D Diagnostic Analysis & XAI',
    subtitle: 'Parkinson’s probability, 360° interactive 3D Grad-CAM brain & reasoning',
  },
  chatbot: {
    title: 'AI Neuro-Assistant',
    subtitle: 'Interactive clinical Q&A tailored to your scan and medical history',
  },
  doctors: {
    title: 'Connect to Doctor',
    subtitle: 'Live GPS detection for nearby neurologists, hospitals, and phone numbers',
  },
  settings: {
    title: 'Pipeline & Settings',
    subtitle: 'Configure FastAPI inference endpoint and review model parameters',
  },
}

export function NeuroLensWorkstation() {
  const [stage, setStage] = useState<Stage>('landing')
  const [patient, setPatient] = useState<PatientProfile | null>(null)

  const [view, setView] = useState<AppView>('upload')
  const [isSidebarOpen, setIsSidebarOpen] = useState(true)
  const [connection, setConnection] = useState<ConnectionSettings>({
    mode: 'live',
    baseUrl: DEFAULT_API_BASE_URL,
  })

  const [prediction, setPrediction] = useState<Prediction | null>(null)
  const [requestedSlice, setRequestedSlice] = useState(DEFAULT_SLICE)
  const [pendingFile, setPendingFile] = useState<File | null>(null)
  const [prescriptionFile, setPrescriptionFile] = useState<File | null>(null)
  const [patientReference, setPatientReference] = useState('')
  const [medicalHistory, setMedicalHistory] = useState('')
  const [pipelineStep, setPipelineStep] = useState(PIPELINE_IDLE)
  const [isUploading, setIsUploading] = useState(false)
  const [uploadError, setUploadError] = useState<string | null>(null)

  useEffect(() => {
    const auth = getFirebaseAuth()
    if (!auth) return
    const unsub = onAuthStateChanged(auth, (user) => {
      if (user) {
        setPatient({
          name: user.displayName || user.email?.split('@')[0] || 'Patient',
          email: user.email || '',
        })
        setStage((prev) => (prev === 'auth' ? 'workspace' : prev))
      }
    })
    return () => unsub()
  }, [])

  async function handleAnalyze() {
    const file = pendingFile
    if (!file) return
    if (!isAcceptedScanName(file.name)) {
      setUploadError('Unsupported file type. Use a .nii, .nii.gz, .png, or .jpg scan.')
      return
    }

    setUploadError(null)
    setIsUploading(true)
    setPipelineStep(0)
    const stepTimer = window.setInterval(() => {
      setPipelineStep((step) => Math.min(step + 1, PIPELINE_STEPS.length - 1))
    }, PIPELINE_STEP_MS)

    try {
      const reference = patientReference.trim() || patient?.name || file.name
      const result = await uploadScan(connection, {
        mriFile: file,
        patientName: reference,
        medicalHistory,
        prescriptionFile,
      })
      const parsed = toPrediction(result.data, result.source)
      setPrediction({ ...parsed, subjectId: reference })
      setPendingFile(null)
      setPipelineStep(PIPELINE_COMPLETE)
      setView('analysis')
    } catch (error) {
      setPipelineStep(PIPELINE_IDLE)
      setUploadError(error instanceof Error ? error.message : 'Upload failed. Try again.')
    } finally {
      window.clearInterval(stepTimer)
      setIsUploading(false)
    }
  }

  function handleNewScan() {
    setPendingFile(null)
    setPrescriptionFile(null)
    setUploadError(null)
    setPipelineStep(PIPELINE_IDLE)
    setView('upload')
  }

  function handleModeChange(mode: ApiMode) {
    setConnection((current) => ({ ...current, mode }))
  }

  function handleBaseUrlApply(baseUrl: string) {
    setConnection((current) => ({ ...current, baseUrl }))
  }

  async function handleSignOut() {
    const auth = getFirebaseAuth()
    if (auth) {
      try {
        await signOut(auth)
      } catch {
        // Ignore signOut errors cleanly
      }
    }
    setPatient(null)
    setStage('landing')
  }

  if (stage === 'landing') {
    return (
      <LandingView
        onGetStarted={() => setStage(patient ? 'workspace' : 'auth')}
        onSignIn={() => setStage(patient ? 'workspace' : 'auth')}
      />
    )
  }

  if (stage === 'auth') {
    return (
      <AuthView
        onBack={() => setStage('landing')}
        onSuccess={(profile) => {
          setPatient(profile)
          setStage('workspace')
          setView('upload')
        }}
      />
    )
  }

  function renderContent(): ReactNode {
    if (view === 'upload') {
      return (
        <HomeIntakeView
          patient={patient}
          pendingFile={pendingFile}
          prescriptionFile={prescriptionFile}
          patientReference={patientReference}
          medicalHistory={medicalHistory}
          isUploading={isUploading}
          pipelineStep={pipelineStep}
          error={uploadError}
          onFileSelected={(file) => {
            setUploadError(null)
            setPendingFile(file)
          }}
          onClearFile={() => setPendingFile(null)}
          onPrescriptionSelected={setPrescriptionFile}
          onPatientReferenceChange={setPatientReference}
          onMedicalHistoryChange={setMedicalHistory}
          onAnalyze={handleAnalyze}
        />
      )
    }

    if (view === 'analysis') {
      if (prediction) {
        return (
          <DiagnosticAnalysisView
            prediction={prediction}
            patient={patient}
            requestedSlice={requestedSlice}
            isSliceLocked
            isSliceUpdating={false}
            onSliceChange={setRequestedSlice}
            onAskAssistant={() => setView('chatbot')}
            onFindDoctor={() => setView('doctors')}
          />
        )
      }
      return <AnalysisEmptyState onStart={() => setView('upload')} />
    }

    if (view === 'chatbot') {
      return <ChatbotView connection={connection} prediction={prediction} />
    }

    if (view === 'doctors') {
      return <ConnectDoctorView connection={connection} prediction={prediction} />
    }

    return (
      <SettingsView
        connection={connection}
        dataSource={prediction?.source ?? (connection.mode === 'live' ? 'live' : 'demo')}
        onModeChange={handleModeChange}
        onBaseUrlApply={handleBaseUrlApply}
      />
    )
  }

  const hasAnalysis = view === 'analysis' && prediction !== null
  const headerInfo = VIEW_HEADERS[view]

  return (
    <div className="flex min-h-dvh print:block">
      <SidebarNav
        isOpen={isSidebarOpen}
        activeView={view}
        isAnalysisAvailable={prediction !== null}
        patient={patient}
        onSelectView={setView}
        onSignOut={() => void handleSignOut()}
      />
      <div className="flex min-w-0 flex-1 flex-col">
        <TopBar
          title={hasAnalysis ? `Screening Report · ${prediction.subjectId}` : headerInfo.title}
          subtitle={headerInfo.subtitle}
          isSidebarOpen={isSidebarOpen}
          onToggleSidebar={() => setIsSidebarOpen((open) => !open)}
          actions={hasAnalysis ? <AnalysisActions onNewScan={handleNewScan} /> : null}
        />
        <main id="main-content" className="min-w-0 flex-1 p-4 md:p-7 print:p-0">
          {renderContent()}
        </main>
      </div>
    </div>
  )
}
