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
      className="glass-panel flex min-w-0 flex-col gap-5 rounded-3xl p-6"
    >
      <div className="space-y-1">
        <p className="font-mono text-[11px] uppercase tracking-widest text-primary">Explainable AI Reasoning</p>
        <h2 id="xai-heading" className="font-display text-xl font-semibold text-foreground">
          Why This Prediction Was Made
        </h2>
      </div>

      {isFallbackModel ? (
        <div className="flex items-start gap-2.5 rounded-2xl border border-warning/35 bg-warning/10 p-3.5 text-xs text-warning">
          <ShieldAlert className="mt-0.5 size-4 shrink-0" />
          <p>
            No trained checkpoint (<code className="font-mono">data/best_convnext_tiny.pth</code> or{' '}
            <code className="font-mono">best_ensemble.pth</code>) found locally. Running ImageNet ConvNeXt-Tiny
            fallback for end-to-end XAI preview.
          </p>
        </div>
      ) : null}

      <p className="text-sm leading-relaxed text-muted-foreground">{summary}</p>

      {medicalHistory || prescriptionSummary ? (
        <div className="glass-card space-y-1.5 rounded-2xl p-4 text-xs">
          <p className="flex items-center gap-1.5 font-semibold text-primary">
            <FileText className="size-3.5" />
            Patient Clinical &amp; Prescription Context
          </p>
          {medicalHistory ? <p className="text-foreground">{medicalHistory}</p> : null}
          {prescriptionSummary ? <p className="font-mono text-[11px] text-muted-foreground">{prescriptionSummary}</p> : null}
        </div>
      ) : null}

      <RegionEvidenceList
        regions={regions}
        status={status}
        focusedRegion={focusedRegion}
        onSelectRegion={onSelectRegion}
      />

      {planeImportance ? (
        <div className="glass-card space-y-2.5 rounded-2xl p-4">
          <p className="flex items-center gap-1.5 text-xs font-semibold text-primary">
            <Layers className="size-3.5" />
            MRI Plane Contribution (View-Attention)
          </p>
          <div className="grid grid-cols-3 gap-2.5 text-center font-mono text-xs">
            {(
              [
                ['Axial', planeImportance.axial],
                ['Coronal', planeImportance.coronal],
                ['Sagittal', planeImportance.sagittal],
              ] as const
            ).map(([label, pct]) => (
              <div key={label} className="neu-inset rounded-xl px-2 py-2.5">
                <p className="text-[11px] text-muted-foreground">{label}</p>
                <p className="mt-0.5 font-semibold text-foreground">{pct.toFixed(1)}%</p>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      {faithfulness && faithfulness.brain_containment_pct != null ? (
        <div className="glass-card space-y-2.5 rounded-2xl p-4 text-xs">
          <p className="flex items-center gap-1.5 font-semibold text-success">
            <Activity className="size-3.5" />
            XAI Faithfulness Verification
          </p>
          <div className="grid grid-cols-2 gap-2 font-mono text-[11px]">
            <div className="neu-inset rounded-xl px-3 py-2">
              <span className="text-muted-foreground">Brain Focus:</span>{' '}
              <span className="font-semibold text-foreground">{faithfulness.brain_containment_pct}%</span>
            </div>
            {faithfulness.deletion_auc != null ? (
              <div className="neu-inset rounded-xl px-3 py-2">
                <span className="text-muted-foreground">Del AUC:</span>{' '}
                <span className="font-semibold text-foreground">{faithfulness.deletion_auc}</span>
              </div>
            ) : null}
            {faithfulness.insertion_auc != null ? (
              <div className="neu-inset rounded-xl px-3 py-2">
                <span className="text-muted-foreground">Ins AUC:</span>{' '}
                <span className="font-semibold text-foreground">{faithfulness.insertion_auc}</span>
              </div>
            ) : null}
            {faithfulness.top20_deletion_drop != null ? (
              <div className="neu-inset rounded-xl px-3 py-2">
                <span className="text-muted-foreground">Top-20% Drop:</span>{' '}
                <span className="font-semibold text-foreground">
                  {(faithfulness.top20_deletion_drop * 100).toFixed(1)}%
                </span>
              </div>
            ) : null}
          </div>
        </div>
      ) : null}

      {ensembleBreakdown && ensembleBreakdown.length > 0 ? (
        <div className="glass-card space-y-2 rounded-2xl p-4 text-xs">
          <p className="font-semibold text-foreground">Ensemble Backbone Contributions</p>
          <div className="space-y-1.5 font-mono text-[11px]">
            {ensembleBreakdown.map((item) => (
              <div key={item.arch} className="flex items-center justify-between text-muted-foreground">
                <span className="font-medium text-foreground">{item.arch}</span>
                <span>
                  wt {item.weight_pct}% · P(PD) {item.prob_pd_pct}%
                </span>
              </div>
            ))}
          </div>
        </div>
      ) : null}

      <div className="grid gap-3 pt-1 sm:grid-cols-2">
        <button
          type="button"
          onClick={onAskAssistant}
          className="neu-btn-soft inline-flex items-center justify-center gap-2 rounded-xl px-3 py-2.5 text-xs font-semibold text-primary transition"
        >
          <Bot className="size-4" />
          Ask AI Assistant
        </button>
        <button
          type="button"
          onClick={onFindDoctor}
          className="neu-btn-primary inline-flex items-center justify-center gap-2 rounded-xl px-3 py-2.5 text-xs font-semibold transition"
        >
          <MapPin className="size-4" />
          Connect to Doctor
        </button>
      </div>

      <p className="mt-auto border-t border-border pt-3 font-mono text-[11px] leading-relaxed text-muted-foreground">
        {xaiMethod || '2.5D ConvNeXt-Tiny · Stage 3+4 Grad-CAM++ · 3D Spatial Localization'}
      </p>
    </section>
  )
}
