import { PanelLeftClose, PanelLeftOpen } from 'lucide-react'
import type { ReactNode } from 'react'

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
    <header className="sticky top-0 z-40 flex h-16 shrink-0 items-center gap-3 border-b border-white/10 bg-[#0b0e14]/95 px-4 backdrop-blur-xl print:hidden md:px-6">
      <button
        type="button"
        onClick={onToggleSidebar}
        aria-expanded={isSidebarOpen}
        aria-controls="sidebar-nav"
        aria-label={isSidebarOpen ? 'Collapse navigation' : 'Expand navigation'}
        className="grid size-9 shrink-0 place-items-center rounded-lg border border-white/10 bg-white/[0.04] text-slate-300 transition hover:bg-white/[0.09] hover:text-white"
      >
        <ToggleIcon className="size-4" aria-hidden />
      </button>
      <div className="min-w-0 flex-1">
        <h1 className="truncate text-sm font-semibold text-slate-100 md:text-base">{title}</h1>
        {subtitle ? <p className="truncate text-xs text-slate-400">{subtitle}</p> : null}
      </div>
      {actions ? <div className="flex shrink-0 items-center gap-2">{actions}</div> : null}
    </header>
  )
}
