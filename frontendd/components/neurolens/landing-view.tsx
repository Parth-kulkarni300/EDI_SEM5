'use client'

import { ArrowRight, Brain, FileText, MapPin, MessageSquare, ShieldCheck } from 'lucide-react'
import { BrandMark } from './brand-mark'

type LandingViewProps = {
  onGetStarted: () => void
  onSignIn: () => void
}

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'MRI & Medical History Intake',
    detail: 'Upload a T1 brain MRI (.nii, .nii.gz, .png, .jpg) along with prior doctor prescriptions and symptoms.',
  },
  {
    step: '02',
    title: '3D Anatomical Grad-CAM Analysis',
    detail: '2.5D ResNet18 estimates Parkinson’s likelihood and highlights affected Substantia Nigra & Basal Ganglia regions in 3D.',
  },
  {
    step: '03',
    title: 'Clinical Assistant & Neurologist Referral',
    detail: 'Ask scan-specific questions via AI Assistant, export a formal PDF report, or locate nearby neurologists.',
  },
]

const CAPABILITIES = [
  {
    icon: Brain,
    title: '360° Z-Anatomy 3D Brain',
    description: 'Inspect deep-brain structures with Layer4 Grad-CAM thermal mapping inside an interactive 3D atlas.',
  },
  {
    icon: FileText,
    title: 'Doctor-Ready PDF Summary',
    description: 'Generate a clean clinical report containing probabilities, axial MRI slices, saliency metrics, and prescriptions.',
  },
  {
    icon: MessageSquare,
    title: 'Scan-Grounded AI Assistant',
    description: 'Discuss your exact MRI findings, percentages, and highlighted regions in plain language.',
  },
  {
    icon: MapPin,
    title: 'Live Neurologist Directory',
    description: 'Locate nearby hospitals and neurology clinics with real-time coordinates and direct phone numbers.',
  },
]

export function LandingView({ onGetStarted, onSignIn }: LandingViewProps) {
  return (
    <div className="min-h-dvh px-4 py-6 md:px-10">
      {/* Header */}
      <header className="glass-panel mx-auto flex max-w-6xl items-center justify-between rounded-2xl px-5 py-3.5">
        <div className="flex items-center gap-3">
          <BrandMark />
          <div>
            <span className="text-base font-semibold tracking-tight text-slate-100">NeuroLens</span>
            <p className="text-xs text-slate-400">Clinical MRI Explainability</p>
          </div>
        </div>
        <div className="flex items-center gap-2.5">
          <button
            type="button"
            onClick={onSignIn}
            className="rounded-lg border border-white/12 bg-white/[0.04] px-4 py-2 text-sm font-medium text-slate-200 transition hover:bg-white/[0.08]"
          >
            Sign in
          </button>
          <button
            type="button"
            onClick={onGetStarted}
            className="inline-flex items-center gap-2 rounded-lg bg-slate-100 px-4 py-2 text-sm font-semibold text-slate-950 transition hover:bg-white"
          >
            Open Workspace
            <ArrowRight className="size-4" />
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto mt-16 max-w-6xl space-y-20 pb-16">
        <section className="grid items-center gap-12 lg:grid-cols-[1.15fr_0.85fr]">
          <div className="space-y-6">
            <div className="inline-flex items-center gap-2 rounded-full border border-white/10 bg-white/[0.04] px-3 py-1 text-xs font-medium text-slate-300">
              <ShieldCheck className="size-3.5 text-emerald-400" />
              Explainable Parkinson’s Decision Support
            </div>
            <h1 className="text-balance text-4xl font-semibold tracking-tight text-slate-50 md:text-5xl">
              Neuroimaging screening with 3D anatomical explainability.
            </h1>
            <p className="max-w-xl text-pretty text-base leading-relaxed text-slate-400 md:text-lg">
              NeuroLens analyzes structural brain MRI scans with a 2.5D ConvNeXt-Tiny model, maps multi-plane Stage 3+4
              Grad-CAM++ evidence onto a 360° anatomical brain atlas, and prepares clear clinical reports for neurologists.
            </p>
            <div className="flex flex-wrap items-center gap-3 pt-2">
              <button
                type="button"
                onClick={onGetStarted}
                className="inline-flex items-center gap-2 rounded-lg bg-blue-600 px-5 py-3 text-sm font-semibold text-white transition hover:bg-blue-500"
              >
                Start MRI Screening
                <ArrowRight className="size-4" />
              </button>
              <button
                type="button"
                onClick={onSignIn}
                className="rounded-lg border border-white/12 bg-white/[0.04] px-5 py-3 text-sm font-medium text-slate-200 transition hover:bg-white/[0.08]"
              >
                Patient Sign In
              </button>
            </div>
          </div>

          {/* Clean Clinical Workflow Card */}
          <div className="glass-panel rounded-2xl p-6">
            <p className="font-mono text-xs uppercase tracking-wider text-slate-400">Diagnostic Workflow</p>
            <div className="mt-5 divide-y divide-white/10">
              {WORKFLOW_STEPS.map((item) => (
                <div key={item.step} className="flex gap-4 py-4 first:pt-0 last:pb-0">
                  <span className="font-mono text-xs font-semibold text-blue-400">{item.step}</span>
                  <div className="space-y-1">
                    <h2 className="text-sm font-semibold text-slate-100">{item.title}</h2>
                    <p className="text-xs leading-relaxed text-slate-400">{item.detail}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Capabilities */}
        <section className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {CAPABILITIES.map((cap) => {
            const Icon = cap.icon
            return (
              <div key={cap.title} className="glass-card rounded-2xl p-5">
                <Icon className="size-5 text-blue-400" />
                <h2 className="mt-4 text-sm font-semibold text-slate-100">{cap.title}</h2>
                <p className="mt-1.5 text-xs leading-relaxed text-slate-400">{cap.description}</p>
              </div>
            )
          })}
        </section>
      </main>
    </div>
  )
}
