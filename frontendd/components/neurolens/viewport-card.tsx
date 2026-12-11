'use client'

import { Box, Grid2x2, Layers, Maximize2 } from 'lucide-react'
import { useState } from 'react'
import type { Prediction, XaiRegionKey } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'
import { Brain3DViewer } from './brain-3d-viewer'
import { IconButton } from './icon-button'
import { ImageStack } from './image-stack'
import { SliceScrubber } from './slice-scrubber'
import { ZoomLightbox } from './zoom-lightbox'

type ViewportMode = '3d' | 'planes' | 'side' | 'overlay' | 'skull'

const VIEWPORT_MODES: { value: ViewportMode; label: string; icon?: typeof Box }[] = [
  { value: '3d', label: '360° 3D Brain', icon: Box },
  { value: 'planes', label: 'Multi-Plane XAI', icon: Grid2x2 },
  { value: 'side', label: '2D Slices (3 Views)', icon: Layers },
  { value: 'overlay', label: 'Grad-CAM++ 2D' },
  { value: 'skull', label: 'Skull-Stripped' },
]

const INLINE_SINGLE_SIZE = 'h-[min(56dvh,560px)] w-auto shrink-0'
const EXPANDED_SINGLE_SIZE = 'h-[min(72dvh,820px)] w-auto shrink-0'
const GRAD_CAM_ALT = 'ConvNeXt-Tiny Stage 3+4 Grad-CAM++ overlay on skull-stripped MRI slice'

type ViewportCanvasProps = {
  prediction: Prediction
  mode: Exclude<ViewportMode, '3d'>
  overlayOpacity: number
  showRoi: boolean
  isExpanded?: boolean
}

function ViewportCanvas2D({ prediction, mode, overlayOpacity, showRoi, isExpanded = false }: ViewportCanvasProps) {
  if (mode === 'planes') {
    const axial = prediction.planes?.axial
    const coronal = prediction.planes?.coronal
    const sagittal = prediction.planes?.sagittal
    return (
      <div className="grid gap-3 sm:grid-cols-2">
        <ImageStack
          baseSrc={axial?.prep_b64 || prediction.prepSrc}
          overlaySrc={axial?.overlay_b64 || prediction.axialOverlaySrc || prediction.overlaySrc}
          overlayOpacity={overlayOpacity}
          showRoi={showRoi}
          alt="Axial Grad-CAM++ overlay"
          label={`Axial · ${prediction.planeImportance?.axial ?? axial?.weight_pct ?? 100}% attn`}
        />
        {coronal ? (
          <ImageStack
            baseSrc={coronal.prep_b64}
            overlaySrc={coronal.overlay_b64}
            overlayOpacity={overlayOpacity}
            alt="Coronal Grad-CAM++ overlay"
            label={`Coronal · ${prediction.planeImportance?.coronal ?? coronal.weight_pct}% attn`}
          />
        ) : null}
        {sagittal ? (
          <ImageStack
            baseSrc={sagittal.prep_b64}
            overlaySrc={sagittal.overlay_b64}
            overlayOpacity={overlayOpacity}
            alt="Sagittal Grad-CAM++ overlay"
            label={`Sagittal · ${prediction.planeImportance?.sagittal ?? sagittal.weight_pct}% attn`}
          />
        ) : null}
        {prediction.contrastOverlaySrc ? (
          <ImageStack
            baseSrc={prediction.planes?.[prediction.topPlane]?.prep_b64 || prediction.prepSrc}
            overlaySrc={prediction.contrastOverlaySrc}
            overlayOpacity={overlayOpacity}
            alt="PD minus HC counterfactual contrast saliency"
            label={`${prediction.topPlaneLabel} PD−HC Contrast`}
          />
        ) : null}
      </div>
    )
  }

  if (mode === 'side') {
    return (
      <div className="grid gap-3 sm:grid-cols-3">
        <ImageStack baseSrc={prediction.rawSrc} alt="Raw axial T1 MRI slice" label="Raw T1 Axial" />
        <ImageStack baseSrc={prediction.prepSrc} alt="Skull-stripped axial slice" label="Skull-Stripped" />
        <ImageStack
          baseSrc={prediction.prepSrc}
          overlaySrc={prediction.overlaySrc}
          overlayOpacity={overlayOpacity}
          showRoi={showRoi}
          alt={GRAD_CAM_ALT}
          label="Stage 3+4 Grad-CAM++"
        />
      </div>
    )
  }

  const isOverlay = mode === 'overlay'

  return (
    <div className="flex justify-center">
      <ImageStack
        className={isExpanded ? EXPANDED_SINGLE_SIZE : INLINE_SINGLE_SIZE}
        baseSrc={prediction.prepSrc}
        overlaySrc={isOverlay ? prediction.overlaySrc : undefined}
        overlayOpacity={overlayOpacity}
        showRoi={isOverlay && showRoi}
        alt={isOverlay ? GRAD_CAM_ALT : 'Skull-stripped axial slice'}
        label={isOverlay ? 'Stage 3+4 Grad-CAM++' : 'Skull-Stripped'}
      />
    </div>
  )
}

type ViewportCardProps = {
  prediction: Prediction
  sliceValue: number
  isSliceLocked: boolean
  isSliceUpdating: boolean
  focusedRegion: XaiRegionKey | null
  onSelectRegion: (region: XaiRegionKey | null) => void
  onSliceChange: (slice: number) => void
}

export function ViewportCard({
  prediction,
  sliceValue,
  isSliceLocked,
  isSliceUpdating,
  focusedRegion,
  onSelectRegion,
  onSliceChange,
}: ViewportCardProps) {
  const [mode, setMode] = useState<ViewportMode>('3d')
  const [overlayOpacity, setOverlayOpacity] = useState(75)
  const [showRoi, setShowRoi] = useState(true)
  const [isExpanded, setIsExpanded] = useState(false)
  const is2D = mode !== '3d'
  const isOpacityEnabled = mode === 'planes' || mode === 'side' || mode === 'overlay'

  return (
    <section aria-labelledby="viewport-heading" className="glass-panel min-w-0 space-y-5 rounded-3xl p-5">
      <div className="flex flex-wrap items-center gap-3">
        <h2 id="viewport-heading" className="sr-only">
          3D and 2D Radiology Viewport
        </h2>
        <div
          role="group"
          aria-label="Viewport mode"
          className="neu-inset inline-flex flex-wrap rounded-2xl p-1"
        >
          {VIEWPORT_MODES.map((option) => {
            const isActive = option.value === mode
            const Icon = option.icon
            return (
              <button
                key={option.value}
                type="button"
                aria-pressed={isActive}
                onClick={() => setMode(option.value)}
                className={cn(
                  'inline-flex h-8 items-center gap-1.5 rounded-xl px-3 text-xs font-medium transition',
                  isActive
                    ? 'neu-btn-primary'
                    : 'text-muted-foreground hover:text-foreground',
                )}
              >
                {Icon ? <Icon className="size-3.5" aria-hidden /> : null}
                {option.label}
              </button>
            )
          })}
        </div>

        {is2D ? (
          <div className="ml-auto flex flex-wrap items-center gap-3">
            <label
              className={cn('flex items-center gap-2 text-xs text-muted-foreground', !isOpacityEnabled && 'opacity-40')}
            >
              Heatmap
              <input
                type="range"
                min={0}
                max={100}
                step={1}
                value={overlayOpacity}
                disabled={!isOpacityEnabled}
                onChange={(event) => setOverlayOpacity(Number(event.target.value))}
                className="w-24 accent-primary"
              />
              <span className="w-9 font-mono font-medium text-foreground">{`${overlayOpacity}%`}</span>
            </label>
            <button
              type="button"
              aria-pressed={showRoi}
              disabled={!isOpacityEnabled}
              onClick={() => setShowRoi((current) => !current)}
              className={cn(
                'h-8 rounded-xl px-3 text-xs font-semibold transition disabled:opacity-40',
                showRoi
                  ? 'neu-btn-primary'
                  : 'neu-btn-soft text-muted-foreground hover:text-foreground',
              )}
            >
              SNpc ROI
            </button>
            <IconButton label="Open fullscreen viewport" onClick={() => setIsExpanded(true)}>
              <Maximize2 className="size-4" aria-hidden />
            </IconButton>
          </div>
        ) : null}
      </div>

      {mode === '3d' ? (
        <Brain3DViewer
          verdict={prediction.verdict}
          probPdPct={prediction.probPdPct}
          saliency={prediction.saliencySummary}
          planeImportance={prediction.planeImportance}
          faithfulness={prediction.faithfulness}
          topPlaneLabel={prediction.topPlaneLabel}
          xaiMethod={prediction.xaiMethod}
          focusedRegion={focusedRegion}
          onSelectRegion={onSelectRegion}
          prepSrc={prediction.prepSrc}
          overlaySrc={prediction.overlaySrc}
        />
      ) : (
        <>
          <div className="neu-inset overflow-hidden rounded-2xl p-3">
            <div className="overflow-hidden rounded-xl bg-[#0F2017] p-2">
              <ViewportCanvas2D
                prediction={prediction}
                mode={mode}
                overlayOpacity={overlayOpacity}
                showRoi={showRoi}
              />
            </div>
          </div>
          <SliceScrubber
            value={sliceValue}
            sliceCount={prediction.slicesCount}
            disabled={isSliceLocked}
            isUpdating={isSliceUpdating}
            onChange={onSliceChange}
          />
        </>
      )}

      {isExpanded && mode !== '3d' ? (
        <ZoomLightbox title="2D MRI & ConvNeXt-Tiny Grad-CAM++" onClose={() => setIsExpanded(false)}>
          <ViewportCanvas2D
            prediction={prediction}
            mode={mode}
            overlayOpacity={overlayOpacity}
            showRoi={showRoi}
            isExpanded
          />
        </ZoomLightbox>
      ) : null}
    </section>
  )
}
