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
      className="grid size-10 place-items-center rounded-lg border border-border bg-surface text-foreground transition-colors hover:border-border-strong hover:bg-surface-raised disabled:pointer-events-none disabled:opacity-40"
    >
      {children}
    </button>
  )
}
