'use client'

import { FileDown, Plus } from 'lucide-react'
import { useState } from 'react'
import { useSaliencyMetrics } from '@/hooks/use-saliency-metrics'
import { buildClinicalSummary, describeAlignment, describeRegions } from '@/lib/neurolens/interpretation'
import type { SaliencyMetrics } from '@/lib/neurolens/saliency'
import type { PatientProfile, Prediction, XaiRegionKey } from '@/lib/neurolens/types'
import { ClinicalPrintReport } from './clinical-print-report'
import { VerdictStrip } from './verdict-strip'
import { ViewportCard } from './viewport-card'
import { XaiReasoningPanel } from './xai-reasoning-panel'

type DiagnosticAnalysisViewProps = {
  prediction: Prediction
  patient: PatientProfile | null
  requestedSlice: number
  isSliceLocked: boolean
  isSliceUpdating: boolean
  onSliceChange: (slice: number) => void
  onAskAssistant: () => void
  onFindDoctor: () => void
}

export function DiagnosticAnalysisView({
  prediction,
  patient,
  requestedSlice,
  isSliceLocked,
  isSliceUpdating,
  onSliceChange,
  onAskAssistant,
  onFindDoctor,
}: DiagnosticAnalysisViewProps) {
  const [focusedRegion, setFocusedRegion] = useState<XaiRegionKey | null>(null)
  const saliency = useSaliencyMetrics(prediction.overlaySrc)
  const serverSummary = prediction.saliencySummary

  const metrics: SaliencyMetrics | null = serverSummary
    ? {
        hasSignal: true,
        midbrainFocusPct: serverSummary.midbrain_focus_pct,
        basalGangliaSharePct: serverSummary.basal_ganglia_pct,
        boundarySharePct: serverSummary.boundary_pct,
      }
    : saliency.status === 'ready'
      ? saliency.metrics
      : null

  const status = serverSummary ? 'ready' : saliency.status
  const alignment = describeAlignment(prediction.verdict, metrics)
  const sliceValue = isSliceLocked ? prediction.currentSlice : requestedSlice
  const summaryText = buildClinicalSummary(prediction, metrics)
  const regionEvidence = metrics ? describeRegions(metrics) : null

  return (
    <>
      <div className="space-y-6 print:hidden">
        <VerdictStrip
          prediction={prediction}
          alignment={alignment}
          midbrainFocusPct={metrics?.midbrainFocusPct ?? null}
        />
        <div className="grid items-start gap-6 xl:grid-cols-[minmax(0,1.75fr)_minmax(0,1fr)]">
          <ViewportCard
            prediction={prediction}
            sliceValue={sliceValue}
            isSliceLocked={isSliceLocked}
            isSliceUpdating={isSliceUpdating}
            focusedRegion={focusedRegion}
            onSelectRegion={setFocusedRegion}
            onSliceChange={onSliceChange}
          />
          <XaiReasoningPanel
            summary={summaryText}
            regions={regionEvidence}
            status={status}
            planeImportance={prediction.planeImportance}
            faithfulness={prediction.faithfulness}
            ensembleBreakdown={prediction.ensembleBreakdown}
            xaiMethod={prediction.xaiMethod}
            modelStatus={prediction.modelStatus}
            focusedRegion={focusedRegion}
            onSelectRegion={setFocusedRegion}
            medicalHistory={prediction.medicalHistory}
            prescriptionSummary={prediction.prescriptionSummary}
            onAskAssistant={onAskAssistant}
            onFindDoctor={onFindDoctor}
          />
        </div>
      </div>

      <ClinicalPrintReport
        prediction={prediction}
        patient={patient}
        summary={summaryText}
        regions={regionEvidence}
        midbrainFocusPct={metrics?.midbrainFocusPct ?? null}
        alignmentLabel={alignment.label}
      />
    </>
  )
}

export function AnalysisActions({ onNewScan }: { onNewScan: () => void }) {
  return (
    <>
      <button
        type="button"
        onClick={onNewScan}
        className="inline-flex h-9 items-center gap-2 rounded-lg border border-white/12 bg-white/[0.04] px-3 text-xs font-medium text-slate-200 transition hover:bg-white/[0.09]"
      >
        <Plus className="size-4" aria-hidden />
        New Scan
      </button>
      <button
        type="button"
        onClick={() => window.print()}
        className="inline-flex h-9 items-center gap-2 rounded-lg bg-slate-100 px-3.5 text-xs font-semibold text-slate-950 transition hover:bg-white"
      >
        <FileDown className="size-4" aria-hidden />
        Export Report (PDF)
      </button>
    </>
  )
}

export function AnalysisEmptyState({ onStart }: { onStart: () => void }) {
  return (
    <section className="glass-panel mx-auto flex min-h-[55dvh] max-w-xl flex-col items-center justify-center gap-4 rounded-2xl p-8 text-center">
      <h2 className="text-lg font-semibold text-slate-100">No MRI scan analyzed yet</h2>
      <p className="max-w-md text-sm text-slate-400">
        Upload a brain MRI scan on the Home screen to see your Parkinson’s likelihood percentage, interactive 360° 3D
        Grad-CAM++ brain model, and clinical reasoning.
      </p>
      <button
        type="button"
        onClick={onStart}
        className="inline-flex h-10 items-center rounded-lg bg-blue-600 px-5 text-sm font-semibold text-white transition hover:bg-blue-500"
      >
        Go to MRI Upload
      </button>
    </section>
  )
}
