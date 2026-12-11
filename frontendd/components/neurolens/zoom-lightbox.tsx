'use client'

import { RotateCcw, X, ZoomIn, ZoomOut } from 'lucide-react'
import { type ReactNode, type WheelEvent, useEffect, useState } from 'react'
import { IconButton } from './icon-button'

const MIN_ZOOM = 1
const MAX_ZOOM = 4
const ZOOM_STEP = 0.25

function clampZoom(value: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, value))
}

type ZoomLightboxProps = {
  title: string
  onClose: () => void
  children: ReactNode
}

export function ZoomLightbox({ title, onClose, children }: ZoomLightboxProps) {
  const [zoom, setZoom] = useState(MIN_ZOOM)

  useEffect(() => {
    function handleKeyDown(event: KeyboardEvent) {
      if (event.key === 'Escape') onClose()
    }
    window.addEventListener('keydown', handleKeyDown)
    return () => window.removeEventListener('keydown', handleKeyDown)
  }, [onClose])

  function handleWheel(event: WheelEvent<HTMLDivElement>) {
    setZoom((current) => clampZoom(current + (event.deltaY < 0 ? ZOOM_STEP : -ZOOM_STEP)))
  }

  return (
    <div
      role="dialog"
      aria-modal="true"
      aria-label={`${title} fullscreen view`}
      className="fixed inset-0 z-50 flex flex-col bg-background/95 p-4 backdrop-blur-sm"
    >
      <div className="mx-auto flex w-full max-w-6xl items-center justify-between gap-3 pb-4">
        <p className="font-mono text-sm text-muted-foreground">{`${title} · ${Math.round(zoom * 100)}%`}</p>
        <div className="flex items-center gap-2">
          <IconButton label="Zoom out" onClick={() => setZoom((current) => clampZoom(current - ZOOM_STEP))} disabled={zoom <= MIN_ZOOM}>
            <ZoomOut className="size-4" aria-hidden />
          </IconButton>
          <IconButton label="Zoom in" onClick={() => setZoom((current) => clampZoom(current + ZOOM_STEP))} disabled={zoom >= MAX_ZOOM}>
            <ZoomIn className="size-4" aria-hidden />
          </IconButton>
          <IconButton label="Reset zoom" onClick={() => setZoom(MIN_ZOOM)}>
            <RotateCcw className="size-4" aria-hidden />
          </IconButton>
          <IconButton label="Close fullscreen view" onClick={onClose} autoFocus>
            <X className="size-4" aria-hidden />
          </IconButton>
        </div>
      </div>
      <div onWheel={handleWheel} className="flex min-h-0 flex-1 items-center justify-center overflow-hidden">
        <div
          className="origin-center transition-transform duration-150 ease-out"
          style={{ transform: `scale(${zoom})` }}
        >
          {children}
        </div>
      </div>
    </div>
  )
}
