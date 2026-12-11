import { DECISION_THRESHOLD } from '@/lib/neurolens/config'
import type { Alignment, AlignmentTone } from '@/lib/neurolens/interpretation'
import type { Prediction } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

const ALIGNMENT_TEXT: Record<AlignmentTone, string> = {
  strong: 'text-emerald-400',
  moderate: 'text-blue-400',
  warning: 'text-amber-400',
}

type VerdictStripProps = {
  prediction: Prediction
  alignment: Alignment
  midbrainFocusPct: number | null
}

export function VerdictStrip({ prediction, alignment, midbrainFocusPct }: VerdictStripProps) {
  const isParkinsons = prediction.verdict === 'PD'
  const classification = isParkinsons
    ? 'Parkinson’s Disease Indicators Detected'
    : 'Healthy Control — Low PD Likelihood'
  const thresholdPct = DECISION_THRESHOLD * 100
  const pdLabel = prediction.probPdPct.toFixed(1)
  const hcLabel = prediction.probHcPct.toFixed(1)

  const radius = 32
  const circumference = 2 * Math.PI * radius
  const dashOffset = circumference - (prediction.probPdPct / 100) * circumference

  return (
    <section aria-label="Diagnostic summary" className="grid gap-4 md:grid-cols-3">
      {/* Parkinson's Percentage Ring Card */}
      <div className="glass-panel flex items-center gap-4 rounded-2xl p-5">
        <div className="relative flex size-20 shrink-0 items-center justify-center">
          <svg className="-rotate-90 size-20" viewBox="0 0 80 80" aria-hidden>
            <circle cx="40" cy="40" r={radius} fill="none" stroke="rgba(255,255,255,0.08)" strokeWidth="6.5" />
            <circle
              cx="40"
              cy="40"
              r={radius}
              fill="none"
              stroke={isParkinsons ? '#e11d48' : '#10b981'}
              strokeWidth="6.5"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
            />
          </svg>
          <span className="absolute font-mono text-sm font-semibold text-slate-100">{`${pdLabel}%`}</span>
        </div>
        <div className="min-w-0 space-y-1">
          <p className="text-xs uppercase tracking-wider text-slate-400">Parkinson’s Likelihood</p>
          <p className="text-sm font-semibold leading-snug text-slate-100">{classification}</p>
          <p className="text-xs text-slate-400">
            Decision threshold: <span className="font-mono text-slate-300">{thresholdPct}%</span>
          </p>
        </div>
      </div>

      {/* Probability Split Bar */}
      <div className="glass-panel flex flex-col justify-between space-y-3 rounded-2xl p-5">
        <div className="flex items-baseline justify-between gap-3">
          <p className="text-xs uppercase tracking-wider text-slate-400">Model Confidence</p>
          <p className="font-mono text-2xl font-semibold text-slate-100">{`${prediction.confidencePct.toFixed(1)}%`}</p>
        </div>
        <div className="relative">
          <div className="flex h-2 overflow-hidden rounded-full bg-black/40">
            <div className="h-full bg-rose-500/85" style={{ width: `${prediction.probPdPct}%` }} />
            <div className="h-full bg-emerald-500/85" style={{ width: `${prediction.probHcPct}%` }} />
          </div>
          <span
            aria-hidden
            className="absolute -top-1 h-4 w-0.5 bg-white"
            style={{ left: `${thresholdPct}%` }}
          />
        </div>
        <p className="flex justify-between font-mono text-xs text-slate-300">
          <span className="text-rose-400">{`PD: ${pdLabel}%`}</span>
          <span className="text-emerald-400">{`Healthy: ${hcLabel}%`}</span>
        </p>
      </div>

      {/* Biological Alignment & Affected Region */}
      <div className="glass-panel flex flex-col justify-between space-y-2 rounded-2xl p-5">
        <p className="text-xs uppercase tracking-wider text-slate-400">Grad-CAM Midbrain Focus</p>
        <p className="flex items-baseline gap-2">
          <span className="font-mono text-2xl font-semibold text-slate-100">
            {midbrainFocusPct === null ? '…' : `${midbrainFocusPct}%`}
          </span>
          <span className="text-xs text-slate-400">in Substantia Nigra zone</span>
        </p>
        <p className={cn('text-xs font-medium', ALIGNMENT_TEXT[alignment.tone])}>{alignment.label}</p>
      </div>
    </section>
  )
}
