'use client'

import { useEffect, useState } from 'react'
import { ANALYSIS_SIZE } from '@/lib/neurolens/config'
import { measureSaliency, type SaliencyMetrics } from '@/lib/neurolens/saliency'

export type SaliencyResult =
  | { status: 'loading' }
  | { status: 'error' }
  | { status: 'ready'; metrics: SaliencyMetrics }

export type SaliencyStatus = SaliencyResult['status']

type TrackedResult = { src: string; result: SaliencyResult }

const LOADING_RESULT: SaliencyResult = { status: 'loading' }

/**
 * Decodes the Grad-CAM overlay into a small canvas and measures its heat distribution.
 * Results are tagged with their source so a stale analysis never reports for a new scan.
 */
export function useSaliencyMetrics(overlaySrc: string): SaliencyResult {
  const [tracked, setTracked] = useState<TrackedResult | null>(null)

  useEffect(() => {
    let isCurrent = true
    const image = new Image()
    image.crossOrigin = 'anonymous'

    const publish = (result: SaliencyResult) => {
      if (isCurrent) setTracked({ src: overlaySrc, result })
    }

    image.onload = () => {
      try {
        const canvas = document.createElement('canvas')
        canvas.width = ANALYSIS_SIZE
        canvas.height = ANALYSIS_SIZE
        const context = canvas.getContext('2d', { willReadFrequently: true })
        if (!context) {
          publish({ status: 'error' })
          return
        }
        context.drawImage(image, 0, 0, ANALYSIS_SIZE, ANALYSIS_SIZE)
        const { data } = context.getImageData(0, 0, ANALYSIS_SIZE, ANALYSIS_SIZE)
        publish({ status: 'ready', metrics: measureSaliency(data, ANALYSIS_SIZE, ANALYSIS_SIZE) })
      } catch {
        publish({ status: 'error' })
      }
    }
    image.onerror = () => publish({ status: 'error' })
    image.src = overlaySrc

    return () => {
      isCurrent = false
      image.onload = null
      image.onerror = null
    }
  }, [overlaySrc])

  return tracked?.src === overlaySrc ? tracked.result : LOADING_RESULT
}
