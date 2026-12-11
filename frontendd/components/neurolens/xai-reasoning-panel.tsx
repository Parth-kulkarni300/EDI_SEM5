import { Bot, FileText, MapPin } from 'lucide-react'
import type { SaliencyStatus } from '@/hooks/use-saliency-metrics'
import type { RegionEvidence } from '@/lib/neurolens/interpretation'
import { RegionEvidenceList } from './region-evidence-list'

type XaiReasoningPanelProps = {
  summary: string
  regions: RegionEvidence[] | null
  status: SaliencyStatus
  medicalHistory?: string
  prescriptionSummary?: string
  onAskAssistant: () => void
  onFindDoctor: () => void
}

export function XaiReasoningPanel({
  summary,
  regions,
  status,
  medicalHistory,
  prescriptionSummary,
  onAskAssistant,
  onFindDoctor,
}: XaiReasoningPanelProps) {
  return (
    <section
      aria-labelledby="xai-heading"
      className="glass-panel flex min-w-0 flex-col gap-5 rounded-2xl p-5 md:p-6"
    >
      <div className="space-y-1">
        <p className="font-mono text-xs uppercase tracking-wider text-slate-400">Explainable AI Reasoning</p>
        <h2 id="xai-heading" className="text-lg font-semibold text-slate-100">
          Why This Claim Was Made
        </h2>
      </div>

      <p className="text-sm leading-relaxed text-slate-300">{summary}</p>

      {medicalHistory || prescriptionSummary ? (
        <div className="glass-card space-y-1.5 rounded-xl p-3.5 text-xs">
          <p className="flex items-center gap-1.5 font-semibold text-emerald-400">
            <FileText className="size-3.5" />
            Patient Clinical &amp; Prescription Context
          </p>
          {medicalHistory ? <p className="text-slate-300">{medicalHistory}</p> : null}
          {prescriptionSummary ? <p className="font-mono text-[11px] text-slate-400">{prescriptionSummary}</p> : null}
        </div>
      ) : null}

      <RegionEvidenceList regions={regions} status={status} />

      <div className="grid gap-2.5 pt-1 sm:grid-cols-2">
        <button
          type="button"
          onClick={onAskAssistant}
          className="inline-flex items-center justify-center gap-2 rounded-lg border border-white/12 bg-white/[0.04] px-3 py-2.5 text-xs font-medium text-slate-200 transition hover:bg-white/[0.09]"
        >
          <Bot className="size-4 text-blue-400" />
          Ask AI Assistant
        </button>
        <button
          type="button"
          onClick={onFindDoctor}
          className="inline-flex items-center justify-center gap-2 rounded-lg bg-blue-600 px-3 py-2.5 text-xs font-semibold text-white transition hover:bg-blue-500"
        >
          <MapPin className="size-4" />
          Connect to Doctor
        </button>
      </div>

      <p className="mt-auto border-t border-white/10 pt-3 font-mono text-[11px] leading-relaxed text-slate-500">
        2.5D ResNet18 · Layer4 Grad-CAM · 3D Spatial Localization
      </p>
    </section>
  )
}
