import type { SaliencyStatus } from '@/hooks/use-saliency-metrics'
import type { RegionEvidence, Tone } from '@/lib/neurolens/interpretation'
import type { XaiRegionKey } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

const BAR_TONE: Record<Tone, string> = {
  strong: 'bg-danger',
  moderate: 'bg-primary',
  weak: 'bg-muted-foreground/55',
  warning: 'bg-warning',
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
        <h3 className="text-sm font-semibold text-foreground">Anatomical region attribution</h3>
        {onSelectRegion ? (
          <span className="font-mono text-[10px] font-medium text-primary">Click row to highlight in 3D</span>
        ) : null}
      </div>
      {status === 'error' ? (
        <p className="text-sm text-muted-foreground">Saliency could not be measured for this overlay.</p>
      ) : null}
      {regions === null && status !== 'error' ? (
        <ul className="space-y-3" aria-label="Measuring region attribution">
          {[0, 1, 2].map((index) => (
            <li key={index} className="neu-inset h-12 animate-pulse rounded-2xl" />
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
                    'w-full space-y-2 rounded-2xl p-3 text-left transition-all',
                    isSelected
                      ? 'neu-inset ring-2 ring-primary/35'
                      : 'glass-card hover:bg-surface-raised/80',
                  )}
                >
                  <div className="flex items-baseline justify-between gap-3">
                    <p className="text-xs font-semibold text-foreground">{region.title}</p>
                    <p className="font-mono text-xs text-muted-foreground">
                      <span className="font-semibold text-foreground">{`${region.sharePct}%`}</span>
                      {` · ${region.level}`}
                    </p>
                  </div>
                  <div className="neu-inset h-2 overflow-hidden rounded-full">
                    <div
                      className={cn('h-full rounded-full transition-[width] duration-500', BAR_TONE[region.tone])}
                      style={{ width: `${Math.min(100, Math.max(3, region.sharePct))}%` }}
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
