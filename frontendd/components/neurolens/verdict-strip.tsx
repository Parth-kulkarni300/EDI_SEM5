import { DECISION_THRESHOLD } from '@/lib/neurolens/config'
import type { Alignment, AlignmentTone } from '@/lib/neurolens/interpretation'
import type { Prediction } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

const ALIGNMENT_TEXT: Record<AlignmentTone, string> = {
  strong: 'text-success',
  moderate: 'text-primary',
  warning: 'text-warning',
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
  const thresholdPct = Math.round((prediction.threshold ?? DECISION_THRESHOLD) * 100)
  const pdLabel = prediction.probPdPct.toFixed(1)
  const hcLabel = prediction.probHcPct.toFixed(1)

  const radius = 32
  const circumference = 2 * Math.PI * radius
  const dashOffset = circumference - (prediction.probPdPct / 100) * circumference

  return (
    <section aria-label="Diagnostic summary" className="grid gap-5 md:grid-cols-3">
      {/* Parkinson's Percentage Ring Card */}
      <div className="glass-panel flex items-center gap-4 rounded-3xl p-5">
        <div className="neu-inset relative flex size-20 shrink-0 items-center justify-center rounded-full">
          <svg className="-rotate-90 size-20" viewBox="0 0 80 80" aria-hidden>
            <circle cx="40" cy="40" r={radius} fill="none" stroke="currentColor" strokeOpacity="0.12" strokeWidth="6" />
            <circle
              cx="40"
              cy="40"
              r={radius}
              fill="none"
              className={isParkinsons ? 'text-danger' : 'text-primary'}
              stroke="currentColor"
              strokeWidth="6"
              strokeLinecap="round"
              strokeDasharray={circumference}
              strokeDashoffset={dashOffset}
            />
          </svg>
          <span className="absolute font-mono text-sm font-semibold text-foreground">{`${pdLabel}%`}</span>
        </div>
        <div className="min-w-0 space-y-1">
          <p className="text-[11px] font-medium uppercase tracking-widest text-muted-foreground">
            Parkinson’s Likelihood
          </p>
          <p className="font-display text-base font-semibold leading-snug text-foreground">{classification}</p>
          <p className="text-xs text-muted-foreground">
            Decision threshold: <span className="font-mono font-medium text-foreground">{thresholdPct}%</span>
          </p>
        </div>
      </div>

      {/* Probability Split Bar */}
      <div className="glass-panel flex flex-col justify-between space-y-3 rounded-3xl p-5">
        <div className="flex items-baseline justify-between gap-3">
          <p className="text-[11px] font-medium uppercase tracking-widest text-muted-foreground">Model Confidence</p>
          <p className="font-display text-2xl font-semibold text-foreground">{`${prediction.confidencePct.toFixed(1)}%`}</p>
        </div>
        <div className="relative">
          <div className="neu-inset flex h-2.5 overflow-hidden rounded-full">
            <div className="h-full bg-danger/85" style={{ width: `${prediction.probPdPct}%` }} />
            <div className="h-full bg-primary/90" style={{ width: `${prediction.probHcPct}%` }} />
          </div>
          <span
            aria-hidden
            className="absolute -top-0.5 h-3.5 w-0.5 bg-foreground"
            style={{ left: `${thresholdPct}%` }}
          />
        </div>
        <p className="flex justify-between font-mono text-xs font-medium">
          <span className="text-danger">{`PD: ${pdLabel}%`}</span>
          <span className="text-primary">{`Healthy: ${hcLabel}%`}</span>
        </p>
      </div>

      {/* Biological Alignment & Affected Region */}
      <div className="glass-panel flex flex-col justify-between space-y-2 rounded-3xl p-5">
        <p className="text-[11px] font-medium uppercase tracking-widest text-muted-foreground">
          Grad-CAM++ Midbrain Focus
        </p>
        <p className="flex items-baseline gap-2">
          <span className="font-display text-2xl font-semibold text-foreground">
            {midbrainFocusPct === null ? '…' : `${midbrainFocusPct}%`}
          </span>
          <span className="text-xs text-muted-foreground">in Substantia Nigra zone</span>
        </p>
        <p className={cn('text-xs font-semibold', ALIGNMENT_TEXT[alignment.tone])}>{alignment.label}</p>
      </div>
    </section>
  )
}
