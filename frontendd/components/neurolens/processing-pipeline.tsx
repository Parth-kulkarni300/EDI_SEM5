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
                className={cn('absolute left-3 top-6 bottom-0 w-px', isDone ? 'bg-foreground/50' : 'bg-border')}
              />
            )}
            <span
              className={cn(
                'relative grid size-6 shrink-0 place-items-center rounded-full border text-sm',
                isDone && 'border-foreground bg-foreground text-background',
                isActive && 'border-foreground text-foreground',
                !isDone && !isActive && 'border-border text-muted-foreground',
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
            <p className={cn('pt-0.5 text-sm', isDone || isActive ? 'text-foreground' : 'text-muted-foreground')}>
              {label}
            </p>
          </li>
        )
      })}
    </ol>
  )
}
