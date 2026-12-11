import { Activity, Bot, FileText, Layers, MapPin, ShieldAlert } from 'lucide-react'
import type { SaliencyStatus } from '@/hooks/use-saliency-metrics'
import type { RegionEvidence } from '@/lib/neurolens/interpretation'
import type {
  EnsembleMemberBreakdown,
  FaithfulnessMetrics,
  PlaneImportance,
  XaiRegionKey,
} from '@/lib/neurolens/types'
import { RegionEvidenceList } from './region-evidence-list'

type XaiReasoningPanelProps = {
  summary: string
  regions: RegionEvidence[] | null
  status: SaliencyStatus
  planeImportance?: PlaneImportance | null
  faithfulness?: FaithfulnessMetrics | null
  ensembleBreakdown?: EnsembleMemberBreakdown[] | null
  xaiMethod?: string
  modelStatus?: string
  focusedRegion: XaiRegionKey | null
  onSelectRegion: (region: XaiRegionKey | null) => void
  medicalHistory?: string
  prescriptionSummary?: string
  onAskAssistant: () => void
  onFindDoctor: () => void
}

export function XaiReasoningPanel({
  summary,
  regions,
  status,
  planeImportance,
  faithfulness,
  ensembleBreakdown,
  xaiMethod,
  modelStatus,
  focusedRegion,
  onSelectRegion,
  medicalHistory,
  prescriptionSummary,
  onAskAssistant,
  onFindDoctor,
}: XaiReasoningPanelProps) {
  const isFallbackModel = modelStatus === 'pretrained_fallback' || modelStatus === 'untrained_fallback'

  return (
    <section
      aria-labelledby="xai-heading"
      className="glass-panel flex min-w-0 flex-col gap-5 rounded-2xl p-5 md:p-6"
    >
      <div className="space-y-1">
        <p className="font-mono text-xs uppercase tracking-wider text-slate-400">Explainable AI Reasoning</p>
        <h2 id="xai-heading" className="text-lg font-semibold text-slate-100">
          Why This Prediction Was Made
        </h2>
      </div>

      {isFallbackModel ? (
        <div className="flex items-start gap-2.5 rounded-xl border border-amber-500/35 bg-amber-500/10 p-3 text-xs text-amber-200">
          <ShieldAlert className="mt-0.5 size-4 shrink-0 text-amber-400" />
          <p>
            No trained checkpoint (<code className="font-mono">data/best_convnext_tiny.pth</code> or{' '}
            <code className="font-mono">best_ensemble.pth</code>) found locally. Running ImageNet ConvNeXt-Tiny
            fallback for end-to-end XAI preview.
          </p>
        </div>
      ) : null}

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

      <RegionEvidenceList
        regions={regions}
        status={status}
        focusedRegion={focusedRegion}
        onSelectRegion={onSelectRegion}
      />

      {planeImportance ? (
        <div className="glass-card space-y-2.5 rounded-xl p-3.5">
          <p className="flex items-center gap-1.5 text-xs font-semibold text-sky-300">
            <Layers className="size-3.5" />
            MRI Plane Contribution (View-Attention)
          </p>
          <div className="grid grid-cols-3 gap-2 text-center font-mono text-xs">
            {(
              [
                ['Axial', planeImportance.axial],
                ['Coronal', planeImportance.coronal],
                ['Sagittal', planeImportance.sagittal],
              ] as const
            ).map(([label, pct]) => (
              <div key={label} className="rounded-lg border border-white/10 bg-black/30 px-2 py-2">
                <p className="text-[11px] text-slate-400">{label}</p>
                <p className="mt-0.5 font-semibold text-slate-100">{pct.toFixed(1)}%</p>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {faithfulness && faithfulness.brain_containment_pct != null ? (
        <div className="glass-card space-y-2 rounded-xl p-3.5 text-xs">
          <p className="flex items-center gap-1.5 font-semibold text-emerald-300">
            <Activity className="size-3.5" />
            XAI Faithfulness Verification
          </p>
          <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
            <div className="rounded-lg border border-white/10 bg-black/25 px-2.5 py-1.5">
              <span className="text-slate-400">Brain Focus:</span>{' '}
              <span className="font-semibold text-slate-100">{faithfulness.brain_containment_pct}%</span>
            </div>
            {faithfulness.deletion_auc != null ? (
              <div className="rounded-lg border border-white/10 bg-black/25 px-2.5 py-1.5">
                <span className="text-slate-400">Del AUC:</span>{' '}
                <span className="font-semibold text-slate-100">{faithfulness.deletion_auc}</span>
              </div>
            ) : null}
            {faithfulness.insertion_auc != null ? (
              <div className="rounded-lg border border-white/10 bg-black/25 px-2.5 py-1.5">
                <span className="text-slate-400">Ins AUC:</span>{' '}
                <span className="font-semibold text-slate-100">{faithfulness.insertion_auc}</span>
              </div>
            ) : null}
            {faithfulness.top20_deletion_drop != null ? (
              <div className="rounded-lg border border-white/10 bg-black/25 px-2.5 py-1.5">
                <span className="text-slate-400">Top-20% Drop:</span>{' '}
                <span className="font-semibold text-slate-100">
                  {(faithfulness.top20_deletion_drop * 100).toFixed(1)}%
                </span>
              </div>
            ) : null}
          </div>
        </div>
      ) : null}

      {ensembleBreakdown && ensembleBreakdown.length > 0 ? (
        <div className="glass-card space-y-2 rounded-xl p-3.5 text-xs">
          <p className="font-semibold text-slate-200">Ensemble Backbone Contributions</p>
          <div className="space-y-1.5 font-mono text-[11px]">
            {ensembleBreakdown.map((item) => (
              <div key={item.arch} className="flex items-center justify-between text-slate-300">
                <span>{item.arch}</span>
                <span>
                  wt {item.weight_pct}% · P(PD) {item.prob_pd_pct}%
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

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
        {xaiMethod || '2.5D ConvNeXt-Tiny · Stage 3+4 Grad-CAM++ · 3D Spatial Localization'}
      </p>
    </section>
  )
}
