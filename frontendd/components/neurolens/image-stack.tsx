import { ROI_BOX } from '@/lib/neurolens/config'
import { cn } from '@/lib/utils'

export type ImageStackProps = {
  baseSrc: string
  alt: string
  label?: string
  overlaySrc?: string
  overlayOpacity?: number
  showRoi?: boolean
  className?: string
}

function RoiReticle() {
  return (
    <div
      aria-hidden
      className="pointer-events-none absolute border border-dashed border-foreground/70 bg-foreground/5"
      style={{
        left: `${ROI_BOX.left * 100}%`,
        top: `${ROI_BOX.top * 100}%`,
        width: `${ROI_BOX.width * 100}%`,
        height: `${ROI_BOX.height * 100}%`,
      }}
    >
      <span className="absolute -top-7 left-1/2 -translate-x-1/2 whitespace-nowrap rounded bg-background/80 px-2 py-0.5 font-mono text-sm text-foreground/80">
        SNpc ROI
      </span>
    </div>
  )
}

export function ImageStack({
  baseSrc,
  alt,
  label,
  overlaySrc,
  overlayOpacity = 100,
  showRoi = false,
  className,
}: ImageStackProps) {
  return (
    <div className={cn('relative aspect-square w-full overflow-hidden rounded-xl bg-[#0D1E15]', className)}>
      <img src={baseSrc} alt={alt} className="absolute inset-0 size-full object-contain" />
      {overlaySrc ? (
        <img
          src={overlaySrc}
          alt=""
          aria-hidden
          className="absolute inset-0 size-full object-contain"
          style={{ opacity: overlayOpacity / 100 }}
        />
      ) : null}
      {showRoi ? <RoiReticle /> : null}
      {label ? (
        <span className="absolute left-2.5 top-2.5 rounded-lg border border-[#F3EDE2]/20 bg-[#0D2117]/85 px-2.5 py-1 font-mono text-xs font-medium text-[#F7F2E9] backdrop-blur-sm">
          {label}
        </span>
      ) : null}
    </div>
  )
}
