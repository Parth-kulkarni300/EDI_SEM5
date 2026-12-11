import type { SaliencyStatus } from '@/hooks/use-saliency-metrics'
import type { RegionEvidence, Tone } from '@/lib/neurolens/interpretation'
import type { XaiRegionKey } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

const BAR_TONE: Record<Tone, string> = {
  strong: 'bg-rose-500',
  moderate: 'bg-orange-400',
  weak: 'bg-slate-400/55',
  warning: 'bg-amber-400',
}

type RegionEvidenceListProps = {
  regions: RegionEvidence[] | null
  status: SaliencyStatus
  focusedRegion?: XaiRegionKey | null
  onSelectRegion?: (region: XaiRegionKey | null) => void
}

export function RegionEvidenceList({
  regions,
  status,
  focusedRegion = null,
  onSelectRegion,
}: RegionEvidenceListProps) {
  return (
    <div className="space-y-3">
      <div className="flex items-center justify-between gap-2">
        <h3 className="text-sm font-medium">Anatomical region attribution</h3>
        {onSelectRegion ? (
          <span className="font-mono text-[10px] text-sky-400">Click row to highlight in 3D</span>
        ) : null}
      </div>
      {status === 'error' ? (
        <p className="text-sm text-muted-foreground">Saliency could not be measured for this overlay.</p>
      ) : null}
      {regions === null && status !== 'error' ? (
        <ul className="space-y-4" aria-label="Measuring region attribution">
          {[0, 1, 2].map((index) => (
            <li key={index} className="h-10 animate-pulse rounded-md bg-surface-raised" />
          ))}
        </ul>
      ) : null}
      {regions ? (
        <ul className="space-y-2.5">
          {regions.map((region) => {
            const isSelected = focusedRegion === region.id
            return (
              <li key={region.id}>
                <button
                  type="button"
                  onClick={() => onSelectRegion?.(isSelected ? null : region.id)}
                  className={cn(
                    'w-full space-y-1.5 rounded-xl border p-2.5 text-left transition',
                    isSelected
                      ? 'border-sky-400/60 bg-sky-500/15'
                      : 'border-white/10 bg-white/[0.02] hover:border-white/20 hover:bg-white/[0.05]',
                  )}
                >
                  <div className="flex items-baseline justify-between gap-3">
                    <p className="text-xs font-medium text-slate-100">{region.title}</p>
                    <p className="font-mono text-xs text-muted-foreground">
                      <span className="font-semibold text-foreground">{`${region.sharePct}%`}</span>
                      {` · ${region.level}`}
                    </p>
                  </div>
                  <div className="h-1.5 overflow-hidden rounded-full bg-background">
                    <div
                      className={cn('h-full rounded-full transition-[width] duration-500', BAR_TONE[region.tone])}
                      style={{ width: `${Math.min(100, Math.max(2, region.sharePct))}%` }}
                    />
                  </div>
                  {region.note ? <p className="text-[11px] text-muted-foreground">{region.note}</p> : null}
                </button>
              </li>
            )
          })}
        </ul>
      ) : null}
    </div>
  )
}
