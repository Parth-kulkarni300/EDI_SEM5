const GRID_CELLS: [col: number, row: number, opacity: number][] = [
  [1, 0, 0.5],
  [2, 0, 0.5],
  [0, 1, 0.5],
  [1, 1, 1],
  [2, 1, 1],
  [3, 1, 0.5],
  [0, 2, 0.5],
  [1, 2, 1],
  [2, 2, 0.35],
  [3, 2, 0.5],
  [1, 3, 0.5],
  [2, 3, 0.5],
]

export function BrandMark() {
  return (
    <div className="flex size-8 shrink-0 items-center justify-center rounded-lg border border-white/12 bg-white/[0.06]">
      <svg viewBox="0 0 24 24" className="size-4 shrink-0 text-slate-100" aria-hidden>
        {GRID_CELLS.map(([col, row, opacity]) => (
          <rect
            key={`${col}-${row}`}
            x={col * 6}
            y={row * 6}
            width={5}
            height={5}
            rx={1}
            fill="currentColor"
            opacity={opacity}
          />
        ))}
      </svg>
    </div>
  )
}
