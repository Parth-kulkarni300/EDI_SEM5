import { PanelLeftClose, PanelLeftOpen } from 'lucide-react'
import type { ReactNode } from 'react'
import { ThemeToggle } from './theme-toggle'

type TopBarProps = {
  title: ReactNode
  subtitle?: string
  isSidebarOpen: boolean
  onToggleSidebar: () => void
  actions?: ReactNode
}

export function TopBar({ title, subtitle, isSidebarOpen, onToggleSidebar, actions }: TopBarProps) {
  const ToggleIcon = isSidebarOpen ? PanelLeftClose : PanelLeftOpen

  return (
    <header className="sticky top-0 z-40 flex h-16 shrink-0 items-center gap-3.5 border-b border-border bg-background/95 px-4 backdrop-blur-md print:hidden md:px-7">
      <button
        type="button"
        onClick={onToggleSidebar}
        aria-expanded={isSidebarOpen}
        aria-controls="sidebar-nav"
        aria-label={isSidebarOpen ? 'Collapse navigation' : 'Expand navigation'}
        className="neu-btn-soft grid size-9 shrink-0 place-items-center rounded-xl text-primary transition"
      >
        <ToggleIcon className="size-4" aria-hidden />
      </button>
      <div className="min-w-0 flex-1">
        <h1 className="font-display truncate text-base font-semibold text-foreground md:text-lg">{title}</h1>
        {subtitle ? <p className="truncate text-xs text-muted-foreground">{subtitle}</p> : null}
      </div>
      <div className="flex shrink-0 items-center gap-2.5">
        <ThemeToggle />
        {actions}
      </div>
    </header>
  )
}
