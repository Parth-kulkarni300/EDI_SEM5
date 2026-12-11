const VIEWER_PLACEHOLDER_COUNT = 3

export function WorkstationSkeleton() {
  return (
    <div role="status" aria-live="polite" className="space-y-6">
      <span className="sr-only">Loading scan analysis</span>
      <div className="glass-panel h-32 animate-pulse rounded-3xl" />
      <div className="glass-panel h-28 animate-pulse rounded-3xl" />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {Array.from({ length: VIEWER_PLACEHOLDER_COUNT }, (_, index) => (
          <div key={index} className="glass-card aspect-square animate-pulse rounded-3xl" />
        ))}
      </div>
      <div className="glass-panel h-80 animate-pulse rounded-3xl" />
    </div>
  )
}
