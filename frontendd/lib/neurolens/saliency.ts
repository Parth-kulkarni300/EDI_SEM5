import {
  BASAL_GANGLIA_BOX,
  BOUNDARY_MARGIN,
  HEAT_FLOOR,
  MIN_HOT_PIXELS,
  ROI_BOX,
  type RegionBox,
} from './config'

export type SaliencyMetrics = {
  hasSignal: boolean
  midbrainFocusPct: number
  basalGangliaSharePct: number
  boundarySharePct: number
}

function isInside(box: RegionBox, x: number, y: number): boolean {
  return x >= box.left && x <= box.left + box.width && y >= box.top && y <= box.top + box.height
}

function isAtMargin(x: number, y: number): boolean {
  return x < BOUNDARY_MARGIN || x > 1 - BOUNDARY_MARGIN || y < BOUNDARY_MARGIN || y > 1 - BOUNDARY_MARGIN
}

/**
 * Measures where Grad-CAM heat sits in a jet-colormapped overlay. Hot pixels are
 * red/yellow (red channel well above blue); the heat weight of each pixel is its
 * red-minus-blue value, so stronger activation counts for more.
 */
export function measureSaliency(pixels: Uint8ClampedArray, width: number, height: number): SaliencyMetrics {
  const mass = { total: 0, midbrain: 0, basalGanglia: 0, boundary: 0 }
  let hotPixelCount = 0

  for (let y = 0; y < height; y += 1) {
    for (let x = 0; x < width; x += 1) {
      const offset = (y * width + x) * 4
      const heat = Math.max(0, pixels[offset] - pixels[offset + 2]) / 255
      if (heat < HEAT_FLOOR) continue

      const normalizedX = (x + 0.5) / width
      const normalizedY = (y + 0.5) / height
      hotPixelCount += 1
      mass.total += heat

      if (isAtMargin(normalizedX, normalizedY)) {
        mass.boundary += heat
      } else if (isInside(ROI_BOX, normalizedX, normalizedY)) {
        mass.midbrain += heat
      } else if (isInside(BASAL_GANGLIA_BOX, normalizedX, normalizedY)) {
        mass.basalGanglia += heat
      }
    }
  }

  const toShare = (part: number) => (mass.total > 0 ? Math.round((part / mass.total) * 100) : 0)

  return {
    hasSignal: hotPixelCount >= MIN_HOT_PIXELS,
    midbrainFocusPct: toShare(mass.midbrain),
    basalGangliaSharePct: toShare(mass.basalGanglia),
    boundarySharePct: toShare(mass.boundary),
  }
}
