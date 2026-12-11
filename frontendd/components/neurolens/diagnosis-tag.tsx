import { cn } from '@/lib/utils'

type DiagnosisTagProps = {
  diagnosis: string
  className?: string
}

export function DiagnosisTag({ diagnosis, className }: DiagnosisTagProps) {
  const isParkinsons = /pd|parkinson/i.test(diagnosis)

  return (
    <span
      className={cn(
        'inline-flex shrink-0 items-center rounded-md border px-2 py-0.5 font-mono text-sm font-semibold',
        isParkinsons ? 'border-danger/40 bg-danger/10 text-danger' : 'border-success/40 bg-success/10 text-success',
        className,
      )}
    >
      {`GT: ${diagnosis}`}
    </span>
  )
}
