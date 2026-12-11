import { Check, Loader2 } from 'lucide-react'
import { PIPELINE_STEPS } from '@/lib/neurolens/config'
import { cn } from '@/lib/utils'

type ProcessingPipelineProps = {
  activeStep: number
}

export function ProcessingPipeline({ activeStep }: ProcessingPipelineProps) {
  const isComplete = activeStep >= PIPELINE_STEPS.length

  return (
    <ol aria-label="Scan processing steps">
      {PIPELINE_STEPS.map((label, index) => {
        const isDone = isComplete || index < activeStep
        const isActive = !isComplete && index === activeStep
        const isLast = index === PIPELINE_STEPS.length - 1

        return (
          <li key={label} aria-current={isActive ? 'step' : undefined} className="relative flex gap-4 pb-6 last:pb-0">
            {isLast ? null : (
              <span
                aria-hidden
                className={cn('absolute left-3.5 top-7 bottom-0 w-px', isDone ? 'bg-primary/60' : 'bg-border-strong')}
              />
            )}
            <span
              className={cn(
                'relative grid size-7 shrink-0 place-items-center rounded-full text-xs font-semibold',
                isDone && 'neu-btn-primary',
                isActive && 'neu-btn-soft border border-primary/40 text-primary',
                !isDone && !isActive && 'neu-inset text-muted-foreground',
              )}
            >
              {isDone ? (
                <Check className="size-3.5" aria-hidden />
              ) : isActive ? (
                <Loader2 className="size-3.5 animate-spin" aria-hidden />
              ) : (
                <span className="font-mono">{index + 1}</span>
              )}
            </span>
            <p className={cn('pt-1 text-sm', isDone || isActive ? 'font-medium text-foreground' : 'text-muted-foreground')}>
              {label}
            </p>
          </li>
        )
      })}
    </ol>
  )
}
