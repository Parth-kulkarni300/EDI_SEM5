const VIEWER_PLACEHOLDER_COUNT = 3

export function WorkstationSkeleton() {
  return (
    <div role="status" aria-live="polite" className="space-y-6">
      <span className="sr-only">Loading scan analysis</span>
      <div className="h-32 animate-pulse rounded-xl bg-surface" />
      <div className="h-28 animate-pulse rounded-xl bg-surface" />
      <div className="grid gap-4 sm:grid-cols-2 xl:grid-cols-3">
        {Array.from({ length: VIEWER_PLACEHOLDER_COUNT }, (_, index) => (
          <div key={index} className="aspect-square animate-pulse rounded-xl bg-surface" />
        ))}
      </div>
      <div className="h-80 animate-pulse rounded-xl bg-surface" />
    </div>
  )
}
