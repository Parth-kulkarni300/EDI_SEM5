'use client'

import { Bot, LogOut, MapPin, ScanSearch, SlidersHorizontal, UploadCloud } from 'lucide-react'
import type { PatientProfile } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'
import { BrandMark } from './brand-mark'

export type AppView = 'upload' | 'analysis' | 'chatbot' | 'doctors' | 'settings'

type NavItem = {
  id: AppView
  label: string
  hint: string
  icon: typeof UploadCloud
}

const NAV_ITEMS: NavItem[] = [
  { id: 'upload', label: 'Home & MRI Upload', hint: 'Scan + Medical History', icon: UploadCloud },
  { id: 'analysis', label: '3D Analysis & XAI', hint: '360° Grad-CAM++ & Risk %', icon: ScanSearch },
  { id: 'chatbot', label: 'AI Neuro-Assistant', hint: 'Ask about your results', icon: Bot },
  { id: 'doctors', label: 'Connect to Doctor', hint: 'Live hospitals & phones', icon: MapPin },
  { id: 'settings', label: 'Pipeline & Settings', hint: 'API & model config', icon: SlidersHorizontal },
]

type SidebarNavProps = {
  isOpen: boolean
  activeView: AppView
  isAnalysisAvailable: boolean
  patient: PatientProfile | null
  onSelectView: (view: AppView) => void
  onSignOut: () => void
}

export function SidebarNav({
  isOpen,
  activeView,
  isAnalysisAvailable,
  patient,
  onSelectView,
  onSignOut,
}: SidebarNavProps) {
  const initials = (patient?.name || 'NL')
    .split(' ')
    .slice(0, 2)
    .map((s) => s[0]?.toUpperCase())
    .join('')

  return (
    <aside
      id="sidebar-nav"
      aria-label="Primary"
      className={cn(
        'sticky top-0 z-40 flex h-dvh shrink-0 flex-col overflow-hidden bg-background transition-[width,opacity] duration-200 print:hidden',
        isOpen ? 'w-[268px] border-r border-border opacity-100' : 'w-0 border-r-0 opacity-0',
      )}
    >
      {/* Brand Header */}
      <div className="flex items-center gap-3 border-b border-border px-5 py-4">
        <BrandMark />
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-2">
            <span className="font-display text-base font-semibold text-foreground">NeuroLens</span>
            <span className="neu-inset rounded-full px-2 py-0.5 font-mono text-[10px] text-primary">
              v4.0
            </span>
          </div>
          <p className="truncate text-[11px] text-muted-foreground">Clinical MRI Screening</p>
        </div>
      </div>

      {/* Patient Profile Card */}
      {patient ? (
        <div className="glass-card mx-3.5 mt-4 rounded-2xl p-3">
          <div className="flex items-center gap-2.5">
            <div className="neu-btn-primary flex size-8 shrink-0 items-center justify-center rounded-xl text-xs font-semibold">
              {initials}
            </div>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium text-foreground">{patient.name}</p>
              <p className="truncate text-[11px] text-muted-foreground">{patient.email}</p>
            </div>
            <button
              type="button"
              title="Sign out"
              onClick={onSignOut}
              className="neu-btn-soft rounded-lg p-1.5 text-muted-foreground transition hover:text-foreground"
            >
              <LogOut className="size-3.5" />
            </button>
          </div>
        </div>
      ) : null}

      {/* Navigation Links */}
      <nav className="flex-1 space-y-2 overflow-y-auto px-3.5 py-5">
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon
          const isCurrent = activeView === item.id
          const isDimmed = item.id === 'analysis' && !isAnalysisAvailable

          return (
            <button
              key={item.id}
              type="button"
              onClick={() => onSelectView(item.id)}
              aria-current={isCurrent ? 'page' : undefined}
              className={cn(
                'flex w-full items-center gap-3 rounded-2xl px-3.5 py-2.5 text-left transition-all',
                isCurrent
                  ? 'neu-inset text-primary'
                  : 'border border-transparent text-muted-foreground hover:bg-surface-raised/80 hover:text-foreground',
                isDimmed && !isCurrent && 'opacity-55',
              )}
            >
              <Icon
                className={cn('size-4 shrink-0', isCurrent ? 'text-primary' : 'text-muted-foreground')}
                aria-hidden
              />
              <div className="min-w-0 flex-1">
                <p className={cn('truncate text-sm', isCurrent ? 'font-semibold text-foreground' : 'font-medium')}>
                  {item.label}
                </p>
                <p className="truncate text-[11px] text-muted-foreground">{item.hint}</p>
              </div>
            </button>
          )
        })}
      </nav>

      {/* Bottom Clinical Quick Notice */}
      <div className="glass-card m-3.5 rounded-2xl p-4">
        <p className="font-display text-sm font-semibold text-foreground">Specialist Consultation</p>
        <p className="mt-1 text-[11px] leading-relaxed text-muted-foreground">
          Locate nearby neurology hospitals and direct phone numbers using live GPS.
        </p>
        <button
          type="button"
          onClick={() => onSelectView('doctors')}
          className="neu-btn-soft mt-3 w-full rounded-xl py-2 text-xs font-semibold text-primary transition"
        >
          Find Nearby Doctors
        </button>
      </div>
    </aside>
  )
}
