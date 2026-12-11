import type { ReactNode } from 'react'

type IconButtonProps = {
  label: string
  onClick: () => void
  disabled?: boolean
  autoFocus?: boolean
  children: ReactNode
}

export function IconButton({ label, onClick, disabled = false, autoFocus = false, children }: IconButtonProps) {
  return (
    <button
      type="button"
      aria-label={label}
      title={label}
      autoFocus={autoFocus}
      disabled={disabled}
      onClick={onClick}
      className="neu-btn-soft grid size-9 place-items-center rounded-xl text-primary transition disabled:pointer-events-none disabled:opacity-40"
    >
      {children}
    </button>
  )
}
