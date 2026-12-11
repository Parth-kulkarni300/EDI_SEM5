'use client'

import { type FormEvent, useState } from 'react'
import { DECISION_THRESHOLD, DEFAULT_API_BASE_URL, DEFAULT_SLICE_COUNT } from '@/lib/neurolens/config'
import type { ApiMode, ConnectionSettings, DataSource } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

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

  function handleSubmit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault()
    onBaseUrlApply(draftBaseUrl.trim() || DEFAULT_API_BASE_URL)
  }

  return (
    <div className="mx-auto grid max-w-5xl items-start gap-6 lg:grid-cols-2">
      <section aria-labelledby="endpoint-heading" className="glass-panel space-y-6 rounded-2xl p-6">
        <div className="space-y-1">
          <h2 id="endpoint-heading" className="text-base font-semibold text-slate-100">
            Inference Endpoint
          </h2>
          <p className="text-sm text-slate-400">Choose where MRI scans, chat queries, and doctor lookups are routed.</p>
        </div>

        <div
          role="group"
          aria-label="Data source mode"
          className="inline-flex rounded-lg border border-white/10 bg-black/30 p-1"
        >
          {MODE_OPTIONS.map((option) => {
            const isActive = connection.mode === option.value
            return (
              <button
                key={option.value}
                type="button"
                aria-pressed={isActive}
                onClick={() => onModeChange(option.value)}
                className={cn(
                  'h-8 rounded-md px-3.5 text-xs font-medium transition',
                  isActive ? 'bg-slate-100 text-slate-950' : 'text-slate-400 hover:text-slate-100',
                )}
              >
                {option.label}
              </button>
            )
          })}
        </div>

        <form onSubmit={handleSubmit} className="space-y-2">
          <label htmlFor="api-base-url" className="text-xs font-medium text-slate-300">
            API Base URL
          </label>
          <div className="flex gap-2">
            <input
              id="api-base-url"
              type="url"
              spellCheck={false}
              value={draftBaseUrl}
              onChange={(event) => setDraftBaseUrl(event.target.value)}
              className="glass-input h-10 min-w-0 flex-1 rounded-lg px-3 font-mono text-sm"
            />
            <button
              type="submit"
              className="h-10 rounded-lg border border-white/12 bg-white/[0.04] px-4 text-sm font-medium text-slate-200 transition hover:bg-white/[0.08]"
            >
              Apply
            </button>
          </div>
        </form>

        <p className="text-xs text-slate-400">{describeConnection(dataSource, connection.baseUrl)}</p>
      </section>

      <section aria-labelledby="model-heading" className="glass-panel space-y-4 rounded-2xl p-6">
        <h2 id="model-heading" className="text-base font-semibold text-slate-100">
          Model &amp; Pipeline Specs
        </h2>
        <dl className="divide-y divide-white/10">
          {MODEL_ROWS.map((row) => (
            <div key={row.term} className="flex flex-wrap justify-between gap-2 py-3">
              <dt className="text-sm text-slate-400">{row.term}</dt>
              <dd className="font-mono text-xs text-slate-200">{row.detail}</dd>
            </div>
          ))}
        </dl>
      </section>
    </div>
  )
}
