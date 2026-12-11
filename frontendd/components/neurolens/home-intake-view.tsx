'use client'

import { ArrowRight, FileCheck2, FileText, Upload, X } from 'lucide-react'
import { type ChangeEvent, useRef, useState } from 'react'
import type { PatientProfile } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'
import { ProcessingPipeline } from './processing-pipeline'
import { ScanUploadDropzone } from './scan-upload-dropzone'

const SYMPTOM_CHIPS = [
  'Resting Tremor',
  'Muscle Rigidity',
  'Slow Movement (Bradykinesia)',
  'Balance / Gait Change',
  'REM Sleep Disturbance',
  'Family History of PD',
  'Prior Levodopa / Carbidopa',
]

type HomeIntakeViewProps = {
  patient: PatientProfile | null
  pendingFile: File | null
  prescriptionFile: File | null
  patientReference: string
  medicalHistory: string
  isUploading: boolean
  pipelineStep: number
  error: string | null
  onFileSelected: (file: File) => void
  onClearFile: () => void
  onPrescriptionSelected: (file: File | null) => void
  onPatientReferenceChange: (value: string) => void
  onMedicalHistoryChange: (value: string) => void
  onAnalyze: () => void
}

export function HomeIntakeView({
  patient,
  pendingFile,
  prescriptionFile,
  patientReference,
  medicalHistory,
  isUploading,
  pipelineStep,
  error,
  onFileSelected,
  onClearFile,
  onPrescriptionSelected,
  onPatientReferenceChange,
  onMedicalHistoryChange,
  onAnalyze,
}: HomeIntakeViewProps) {
  const prescInputRef = useRef<HTMLInputElement | null>(null)
  const [selectedChips, setSelectedChips] = useState<string[]>([])

  function toggleChip(chip: string) {
    const exists = selectedChips.includes(chip)
    const next = exists ? selectedChips.filter((c) => c !== chip) : [...selectedChips, chip]
    setSelectedChips(next)

    const customLines = medicalHistory
      .split('\n')
      .filter((line) => !line.startsWith('Symptoms/History:'))
      .join('\n')
      .trim()
    const chipLine = next.length > 0 ? `Symptoms/History: ${next.join(', ')}` : ''
    onMedicalHistoryChange([chipLine, customLines].filter(Boolean).join('\n'))
  }

  function handlePrescriptionChange(e: ChangeEvent<HTMLInputElement>) {
    const f = e.target.files?.[0] ?? null
    onPrescriptionSelected(f)
  }

  return (
    <div className="mx-auto max-w-5xl space-y-6 py-2">
      <header className="glass-panel rounded-3xl p-7">
        <p className="font-mono text-xs uppercase tracking-widest text-primary">Patient Screening Intake</p>
        <h2 className="font-display mt-1.5 text-2xl font-semibold text-foreground md:text-3xl">
          Welcome{patient?.name ? `, ${patient.name}` : ''}
        </h2>
        <p className="mt-2 max-w-2xl text-sm leading-relaxed text-muted-foreground">
          Upload a brain MRI scan and any previous doctor prescription or medical problem history. Our model evaluates
          Parkinson’s probability, explains the Grad-CAM++ regions, and builds a 360° 3D anatomical view.
        </p>
      </header>

      {isUploading ? (
        <div className="glass-panel space-y-6 rounded-3xl p-8">
          <div className="space-y-1">
            <h3 className="font-display text-lg font-semibold text-foreground">
              Analyzing Brain MRI &amp; Clinical Context
            </h3>
            <p className="text-sm text-muted-foreground">
              Running preprocessing, 2.5D ConvNeXt-Tiny inference, and multi-plane Stage 3+4 Grad-CAM++…
            </p>
          </div>
          <ProcessingPipeline activeStep={pipelineStep} />
        </div>
      ) : (
        <div className="space-y-6">
          <div className="grid gap-6 lg:grid-cols-2">
            {/* Left Card: MRI Scan Upload */}
            <section className="glass-panel flex flex-col justify-between space-y-5 rounded-3xl p-6">
              <div className="space-y-1">
                <span className="font-mono text-xs uppercase tracking-widest text-primary">01 · Brain MRI</span>
                <h3 className="font-display text-lg font-semibold text-foreground">Upload Brain MRI Scan</h3>
                <p className="text-xs text-muted-foreground">
                  Supports 3D NIfTI volumes (.nii, .nii.gz) or 2D axial slices (.png, .jpg)
                </p>
              </div>

              <ScanUploadDropzone
                pendingFile={pendingFile}
                onFileSelected={onFileSelected}
                onClearFile={onClearFile}
              />

              <div className="grid gap-3 sm:grid-cols-2">
                <div className="space-y-1.5">
                  <label htmlFor="patient-reference" className="text-xs font-medium text-foreground">
                    Patient Reference ID
                  </label>
                  <input
                    id="patient-reference"
                    type="text"
                    maxLength={64}
                    value={patientReference}
                    onChange={(e) => onPatientReferenceChange(e.target.value)}
                    placeholder={patient?.name || 'e.g. Patient-104'}
                    className="glass-input h-10 w-full rounded-xl px-3 text-sm"
                  />
                </div>
                <div className="space-y-1.5">
                  <p className="text-xs font-medium text-foreground">Imaging Modality</p>
                  <p className="neu-inset flex h-10 items-center rounded-xl px-3 font-mono text-xs text-muted-foreground">
                    Structural T1 MRI (Axial)
                  </p>
                </div>
              </div>
            </section>

            {/* Right Card: Prescription & Previous Medical Problem */}
            <section className="glass-panel flex flex-col justify-between space-y-5 rounded-3xl p-6">
              <div className="space-y-1">
                <span className="font-mono text-xs uppercase tracking-widest text-muted-foreground">
                  02 · Medical History (Optional)
                </span>
                <h3 className="font-display text-lg font-semibold text-foreground">
                  Doctor Prescription &amp; Past Symptoms
                </h3>
                <p className="text-xs text-muted-foreground">
                  Attach a previous prescription/report or note existing neurological conditions
                </p>
              </div>

              <div className="neu-inset rounded-2xl p-4">
                <input
                  ref={prescInputRef}
                  type="file"
                  accept=".pdf,.png,.jpg,.jpeg,.txt"
                  onChange={handlePrescriptionChange}
                  className="hidden"
                />
                {prescriptionFile ? (
                  <div className="flex items-center justify-between gap-3">
                    <div className="flex min-w-0 items-center gap-3">
                      <div className="neu-btn-soft flex size-9 shrink-0 items-center justify-center rounded-xl text-success">
                        <FileCheck2 className="size-4" />
                      </div>
                      <div className="min-w-0">
                        <p className="truncate text-sm font-medium text-foreground">{prescriptionFile.name}</p>
                        <p className="text-xs text-muted-foreground">Prescription attached</p>
                      </div>
                    </div>
                    <button
                      type="button"
                      onClick={() => onPrescriptionSelected(null)}
                      className="neu-btn-soft rounded-lg p-1.5 text-muted-foreground hover:text-foreground"
                      aria-label="Remove prescription"
                    >
                      <X className="size-4" />
                    </button>
                  </div>
                ) : (
                  <button
                    type="button"
                    onClick={() => prescInputRef.current?.click()}
                    className="flex w-full items-center justify-center gap-2 py-2 text-xs font-medium text-primary transition hover:opacity-80"
                  >
                    <Upload className="size-4 text-primary" />
                    <span>Upload Doctor Prescription or Report (.pdf, .png, .jpg, .txt)</span>
                  </button>
                )}
              </div>

              <div className="space-y-2">
                <p className="text-xs font-medium text-foreground">Prior Symptoms / Conditions</p>
                <div className="flex flex-wrap gap-2">
                  {SYMPTOM_CHIPS.map((chip) => {
                    const active = selectedChips.includes(chip)
                    return (
                      <button
                        key={chip}
                        type="button"
                        onClick={() => toggleChip(chip)}
                        className={cn(
                          'rounded-full px-3 py-1 text-xs font-medium transition',
                          active
                            ? 'neu-btn-primary'
                            : 'neu-btn-soft text-muted-foreground hover:text-foreground',
                        )}
                      >
                        {chip}
                      </button>
                    )
                  })}
                </div>
              </div>

              <div className="space-y-1.5">
                <label
                  htmlFor="medical-notes"
                  className="flex items-center gap-1.5 text-xs font-medium text-foreground"
                >
                  <FileText className="size-3.5 text-primary" />
                  Medical Notes &amp; Current Medications
                </label>
                <textarea
                  id="medical-notes"
                  rows={3}
                  value={medicalHistory}
                  onChange={(e) => onMedicalHistoryChange(e.target.value)}
                  placeholder="Describe any resting tremor, stiffness, medications, or clinical history…"
                  className="glass-input w-full rounded-xl p-3 text-sm"
                />
              </div>
            </section>
          </div>

          {error ? (
            <div
              role="alert"
              className="rounded-2xl border border-danger/30 bg-danger/10 px-4 py-3 text-sm font-medium text-danger"
            >
              {error}
            </div>
          ) : null}

          <button
            type="button"
            onClick={onAnalyze}
            disabled={!pendingFile}
            className="neu-btn-primary flex h-12 w-full items-center justify-center gap-2 rounded-2xl text-sm font-semibold transition disabled:cursor-not-allowed disabled:opacity-45"
          >
            Analyze MRI &amp; Generate 3D Report
            <ArrowRight className="size-4" />
          </button>
        </div>
      )}
    </div>
  )
}
