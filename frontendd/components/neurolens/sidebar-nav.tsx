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
  { id: 'analysis', label: '3D Analysis & XAI', hint: '360° Grad-CAM & Risk %', icon: ScanSearch },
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
  const initials = (patient?.name || 'PG')
    .split(' ')
    .slice(0, 2)
    .map((s) => s[0]?.toUpperCase())
    .join('')

  return (
    <aside
      id="sidebar-nav"
      aria-label="Primary"
      className={cn(
        'glass-panel sticky top-0 z-40 flex h-dvh shrink-0 flex-col overflow-hidden border-r border-white/10 transition-[width,opacity] duration-200 print:hidden',
        isOpen ? 'w-[260px] opacity-100' : 'w-0 border-r-0 opacity-0',
      )}
    >
      {/* Brand Header */}
      <div className="flex items-center gap-3 border-b border-white/10 px-5 py-4">
        <BrandMark />
        <div className="min-w-0 flex-1">
          <div className="flex items-center justify-between gap-2">
            <span className="text-sm font-semibold tracking-tight text-slate-100">NeuroLens</span>
            <span className="rounded border border-white/10 bg-white/[0.04] px-1.5 py-0.5 font-mono text-[10px] text-slate-400">
              v3.0
            </span>
          </div>
          <p className="truncate text-[11px] text-slate-400">Clinical MRI Screening</p>
        </div>
      </div>

      {/* Patient Profile Card */}
      {patient ? (
        <div className="mx-3 mt-4 rounded-xl border border-white/10 bg-white/[0.03] p-3">
          <div className="flex items-center gap-2.5">
            <div className="flex size-8 shrink-0 items-center justify-center rounded-lg bg-blue-600 text-xs font-semibold text-white">
              {initials}
            </div>
            <div className="min-w-0 flex-1">
              <p className="truncate text-sm font-medium text-slate-100">{patient.name}</p>
              <p className="truncate text-[11px] text-slate-400">{patient.email}</p>
            </div>
            <button
              type="button"
              title="Sign out"
              onClick={onSignOut}
              className="rounded-md p-1.5 text-slate-400 transition hover:bg-white/10 hover:text-white"
            >
              <LogOut className="size-3.5" />
            </button>
          </div>
        </div>
      ) : null}

      {/* Navigation Links */}
      <nav className="flex-1 space-y-1 overflow-y-auto px-3 py-4">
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
                'flex w-full items-center gap-3 rounded-xl px-3 py-2.5 text-left transition-colors',
                isCurrent
                  ? 'border border-white/12 bg-white/[0.09] text-white'
                  : 'border border-transparent text-slate-400 hover:bg-white/[0.04] hover:text-slate-100',
                isDimmed && !isCurrent && 'opacity-55',
              )}
            >
              <Icon className={cn('size-4 shrink-0', isCurrent ? 'text-blue-400' : 'text-slate-400')} aria-hidden />
              <div className="min-w-0 flex-1">
                <p className="truncate text-sm font-medium">{item.label}</p>
                <p className="truncate text-[11px] text-slate-500">{item.hint}</p>
              </div>
            </button>
          )
        })}
      </nav>

      {/* Bottom Clinical Quick Notice */}
      <div className="m-3 rounded-xl border border-white/10 bg-white/[0.03] p-3.5">
        <p className="text-xs font-medium text-slate-200">Specialist Consultation</p>
        <p className="mt-1 text-[11px] leading-relaxed text-slate-400">
          Locate nearby neurology hospitals and direct phone numbers using live GPS.
        </p>
        <button
          type="button"
          onClick={() => onSelectView('doctors')}
          className="mt-2.5 w-full rounded-lg border border-white/12 bg-white/[0.06] py-1.5 text-xs font-medium text-slate-200 transition hover:bg-white/[0.12]"
        >
          Find Nearby Doctors
        </button>
      </div>
    </aside>
  )
}
