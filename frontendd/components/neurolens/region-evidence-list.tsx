import type { RegionEvidence, Tone } from '@/lib/neurolens/interpretation'
import type { SaliencyStatus } from '@/hooks/use-saliency-metrics'
import { cn } from '@/lib/utils'

const BAR_TONE: Record<Tone, string> = {
  strong: 'bg-blue-500',
  moderate: 'bg-blue-400/75',
  weak: 'bg-slate-400/45',
  warning: 'bg-amber-400',
}

type RegionEvidenceListProps = {
  regions: RegionEvidence[] | null
  status: SaliencyStatus
}

export function RegionEvidenceList({ regions, status }: RegionEvidenceListProps) {
  return (
    <div className="space-y-4">
      <h3 className="text-sm font-medium">Anatomical region attribution</h3>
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
        <ul className="space-y-4">
          {regions.map((region) => (
            <li key={region.id} className="space-y-2">
              <div className="flex items-baseline justify-between gap-3">
                <p className="text-sm font-medium">{region.title}</p>
                <p className="font-mono text-sm text-muted-foreground">
                  <span className="text-foreground">{`${region.sharePct}%`}</span>
                  {` · ${region.level}`}
                </p>
              </div>
              <div className="h-1 overflow-hidden rounded-full bg-background">
                <div
                  className={cn('h-full rounded-full transition-[width] duration-500', BAR_TONE[region.tone])}
                  style={{ width: `${region.sharePct}%` }}
                />
              </div>
              {region.note ? <p className="text-sm text-muted-foreground">{region.note}</p> : null}
            </li>
          ))}
        </ul>
      ) : null}
    </div>
  )
}
