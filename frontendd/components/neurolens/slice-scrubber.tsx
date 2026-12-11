'use client'

import { SLICE_PRESETS, presetSliceIndex } from '@/lib/neurolens/config'
import { cn } from '@/lib/utils'

type SliceScrubberProps = {
  value: number
  sliceCount: number
  disabled: boolean
  isUpdating: boolean
  onChange: (slice: number) => void
}

export function SliceScrubber({ value, sliceCount, disabled, isUpdating, onChange }: SliceScrubberProps) {
  const lastIndex = Math.max(sliceCount - 1, 0)
  const helpText = disabled
    ? 'Uploaded scans show the slice the model selected. Load a PPMI case to scrub slices.'
    : isUpdating
      ? 'Updating prediction for this slice…'
      : 'Drag to move through axial slices, or jump to a preset.'

  return (
    <div className="space-y-3">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <label htmlFor="slice-range" className="text-sm font-medium">
          Axial slice
        </label>
        <p className="font-mono text-sm text-muted-foreground">
          Slice <span className="text-foreground">{value}</span>
          {` / ${lastIndex}`}
        </p>
      </div>
      <input
        id="slice-range"
        type="range"
        min={0}
        max={lastIndex}
        step={1}
        value={value}
        disabled={disabled}
        aria-describedby="slice-help"
        onChange={(event) => onChange(Number(event.target.value))}
        className="w-full accent-foreground disabled:opacity-40"
      />
      <div role="group" aria-label="Slice presets" className="flex flex-wrap gap-2">
        {SLICE_PRESETS.map((preset) => {
          const index = presetSliceIndex(preset.position, sliceCount)
          const isActive = value === index
          return (
            <button
              key={preset.label}
              type="button"
              disabled={disabled}
              aria-pressed={isActive}
              onClick={() => onChange(index)}
              className={cn(
                'h-8 rounded-full border px-3 text-sm transition-colors disabled:opacity-40',
                isActive
                  ? 'border-foreground bg-foreground text-background'
                  : 'border-border-strong text-muted-foreground hover:text-foreground',
              )}
            >
              {preset.label}
            </button>
          )
        })}
      </div>
      <p id="slice-help" className="text-sm text-muted-foreground">
        {helpText}
      </p>
    </div>
  )
}
