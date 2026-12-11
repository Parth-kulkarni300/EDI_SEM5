const GRID_CELLS: [col: number, row: number, opacity: number][] = [
  [1, 0, 0.55],
  [2, 0, 0.55],
  [0, 1, 0.55],
  [1, 1, 1],
  [2, 1, 1],
  [3, 1, 0.55],
  [0, 2, 0.55],
  [1, 2, 1],
  [2, 2, 0.4],
  [3, 2, 0.55],
  [1, 3, 0.55],
  [2, 3, 0.55],
]

export function BrandMark() {
  return (
    <div className="neu-btn-soft flex size-9 shrink-0 items-center justify-center rounded-xl">
      <svg viewBox="0 0 24 24" className="size-4 shrink-0 text-primary" aria-hidden>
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
