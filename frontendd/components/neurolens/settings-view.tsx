'use client'

import { type FormEvent, useState } from 'react'
import { DECISION_THRESHOLD, DEFAULT_API_BASE_URL, DEFAULT_SLICE_COUNT } from '@/lib/neurolens/config'
import type { ApiMode, ConnectionSettings, DataSource } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'
import { useThemeMode } from './theme-toggle'

const MODE_OPTIONS: { value: ApiMode; label: string }[] = [
  { value: 'live', label: 'Live FastAPI' },
  { value: 'demo', label: 'Interactive Demo' },
]

const MODEL_ROWS = [
  { term: 'Architecture', detail: '2.5D ConvNeXt-Tiny (9-View Ortho / Ensemble)' },
  { term: '3D Explainability', detail: 'Stage 3+4 Grad-CAM++ + Z-Anatomy GLB' },
  { term: 'Decision threshold', detail: `PD when probability ≥ ${DECISION_THRESHOLD.toFixed(2)}` },
  { term: 'Volume normalization', detail: `${DEFAULT_SLICE_COUNT} axial slices, 1.0mm isotropic` },
  { term: 'Preprocessing', detail: 'RAS reorientation, Otsu skull-stripping' },
  { term: 'Specialist lookup', detail: 'Live GPS + OpenStreetMap Overpass' },
]

function describeConnection(dataSource: DataSource | undefined, baseUrl: string): string {
  switch (dataSource) {
    case 'live':
      return `Connected to FastAPI backend at ${baseUrl}.`
    case 'fallback':
      return 'Backend unreachable. Showing fallback preview data.'
    case 'demo':
      return 'Interactive Demo mode active.'
    default:
      return 'Ready for live inference.'
  }
}

type SettingsViewProps = {
  connection: ConnectionSettings
  dataSource: DataSource | undefined
  onModeChange: (mode: ApiMode) => void
  onBaseUrlApply: (baseUrl: string) => void
}

export function SettingsView({ connection, dataSource, onModeChange, onBaseUrlApply }: SettingsViewProps) {
  const [draftBaseUrl, setDraftBaseUrl] = useState(connection.baseUrl)
  const { theme, setTheme } = useThemeMode()

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    onBaseUrlApply(draftBaseUrl.trim() || DEFAULT_API_BASE_URL)
  }

  return (
    <div className="mx-auto grid max-w-5xl items-start gap-6 lg:grid-cols-2">
      <section aria-labelledby="endpoint-heading" className="glass-panel space-y-6 rounded-3xl p-6">
        <div className="space-y-1">
          <h2 id="endpoint-heading" className="font-display text-lg font-semibold text-foreground">
            Inference Endpoint
          </h2>
          <p className="text-sm text-muted-foreground">
            Choose where MRI scans, chat queries, and doctor lookups are routed.
          </p>
        </div>

        <div role="group" aria-label="Data source mode" className="neu-inset inline-flex rounded-2xl p-1">
          {MODE_OPTIONS.map((option) => {
            const isActive = connection.mode === option.value
            return (
              <button
                key={option.value}
                type="button"
                aria-pressed={isActive}
                onClick={() => onModeChange(option.value)}
                className={cn(
                  'h-8 rounded-xl px-4 text-xs font-semibold transition',
                  isActive ? 'neu-btn-primary' : 'text-muted-foreground hover:text-foreground',
                )}
              >
                {option.label}
              </button>
            )
          })}
        </div>

        <form onSubmit={handleSubmit} className="space-y-2">
          <label htmlFor="api-base-url" className="text-xs font-medium text-foreground">
            API Base URL
          </label>
          <div className="flex gap-2.5">
            <input
              id="api-base-url"
              type="url"
              spellCheck={false}
              value={draftBaseUrl}
              onChange={(event) => setDraftBaseUrl(event.target.value)}
              className="glass-input h-10 min-w-0 flex-1 rounded-xl px-3 font-mono text-sm"
            />
            <button type="submit" className="neu-btn-soft h-10 rounded-xl px-4 text-sm font-semibold text-primary">
              Apply
            </button>
          </div>
        </form>

        <p className="text-xs text-muted-foreground">{describeConnection(dataSource, connection.baseUrl)}</p>

        <div className="space-y-2 border-t border-border pt-4">
          <p className="text-xs font-medium text-foreground">Appearance Theme</p>
          <div className="neu-inset inline-flex rounded-2xl p-1">
            {(
              [
                ['light', 'Warm Parchment (Light)'],
                ['dark', 'Deep Forest (Dark)'],
              ] as const
            ).map(([tKey, label]) => (
              <button
                key={tKey}
                type="button"
                onClick={() => setTheme(tKey)}
                className={cn(
                  'h-8 rounded-xl px-3.5 text-xs font-semibold transition',
                  theme === tKey ? 'neu-btn-primary' : 'text-muted-foreground hover:text-foreground',
                )}
              >
                {label}
              </button>
            ))}
          </div>
        </div>
      </section>

      <section aria-labelledby="model-heading" className="glass-panel space-y-4 rounded-3xl p-6">
        <h2 id="model-heading" className="font-display text-lg font-semibold text-foreground">
          Model &amp; Pipeline Specs
        </h2>
        <dl className="divide-y divide-border">
          {MODEL_ROWS.map((row) => (
            <div key={row.term} className="flex flex-wrap justify-between gap-2 py-3">
              <dt className="text-sm text-muted-foreground">{row.term}</dt>
              <dd className="font-mono text-xs font-medium text-foreground">{row.detail}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  )
}
