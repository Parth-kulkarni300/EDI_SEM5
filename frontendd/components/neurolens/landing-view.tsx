import { ArrowRight, Bot, Brain, MapPin, ShieldCheck, Upload } from 'lucide-react'
import { BrandMark } from './brand-mark'
import { ThemeToggle } from './theme-toggle'

type LandingViewProps = {
  onGetStarted: () => void
  onSignIn: () => void
}

const WORKFLOW_STEPS = [
  {
    step: '01',
    title: 'MRI & History Intake',
    detail: 'Upload a brain MRI scan (.nii, .nii.gz, .png, .jpg) and optionally attach a doctor prescription or clinical notes.',
  },
  {
    step: '02',
    title: 'ConvNeXt-Tiny & 3D Grad-CAM++',
    detail: 'Generates Parkinson’s likelihood, multi-plane Stage 3+4 saliency, and maps hotspots directly onto a 360° 3D brain.',
  },
  {
    step: '03',
    title: 'AI Assistant & Neurologist Finder',
    detail: 'Ask scan-grounded questions, export a formal PDF clinical report, and find nearby neurologists via live GPS.',
  },
]

const CAPABILITIES = [
  {
    icon: Upload,
    title: 'Simple MRI & Report Upload',
    description: 'Supports 3D NIfTI volumes and 2D axial slices with optional prescription & symptom context.',
  },
  {
    icon: Brain,
    title: '360° Z-Anatomy 3D Brain',
    description: 'Inspect Substantia Nigra and Basal Ganglia saliency interactively with X-Ray & Cutaway modes.',
  },
  {
    icon: Bot,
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
      <header className="glass-panel mx-auto flex max-w-6xl items-center justify-between rounded-2xl px-6 py-4">
        <div className="flex items-center gap-3">
          <BrandMark />
          <div>
            <span className="font-display text-lg font-semibold text-foreground">NeuroLens</span>
            <p className="text-xs text-muted-foreground">Clinical MRI Explainability</p>
          </div>
        </div>
        <div className="flex items-center gap-3">
          <ThemeToggle />
          <button
            type="button"
            onClick={onSignIn}
            className="neu-btn-soft rounded-xl px-4 py-2 text-sm font-medium transition"
          >
            Sign in
          </button>
          <button
            type="button"
            onClick={onGetStarted}
            className="neu-btn-primary inline-flex items-center gap-2 rounded-xl px-4 py-2 text-sm font-semibold transition"
          >
            Open Workspace
            <ArrowRight className="size-4" />
          </button>
        </div>
      </header>

      {/* Main Content */}
      <main className="mx-auto mt-14 max-w-6xl space-y-16 pb-16">
        <section className="grid items-center gap-12 lg:grid-cols-[1.15fr_0.85fr]">
          <div className="space-y-6">
            <div className="neu-inset inline-flex items-center gap-2 rounded-full px-3.5 py-1.5 text-xs font-medium text-primary">
              <ShieldCheck className="size-3.5 text-primary" />
              Explainable Parkinson’s Decision Support
            </div>
            <h1 className="font-display text-balance text-4xl font-semibold leading-[1.12] text-foreground md:text-5xl">
              Neuroimaging screening with 3D anatomical explainability.
            </h1>
            <p className="max-w-xl text-pretty text-base leading-relaxed text-muted-foreground md:text-lg">
              NeuroLens analyzes structural brain MRI scans with a 2.5D ConvNeXt-Tiny model, maps multi-plane Stage 3+4
              Grad-CAM++ evidence onto a 360° anatomical brain atlas, and prepares clear clinical reports for neurologists.
            </p>
            <div className="flex flex-wrap items-center gap-3.5 pt-2">
              <button
                type="button"
                onClick={onGetStarted}
                className="neu-btn-primary inline-flex items-center gap-2 rounded-xl px-5 py-3 text-sm font-semibold transition"
              >
                Start MRI Screening
                <ArrowRight className="size-4" />
              </button>
              <button
                type="button"
                onClick={onSignIn}
                className="neu-btn-soft rounded-xl px-5 py-3 text-sm font-medium transition"
              >
                Patient Sign In
              </button>
            </div>
          </div>

          {/* Clean Clinical Workflow Card */}
          <div className="glass-panel rounded-3xl p-7">
            <p className="font-mono text-xs uppercase tracking-widest text-primary">Diagnostic Workflow</p>
            <div className="mt-5 divide-y divide-border">
              {WORKFLOW_STEPS.map((item) => (
                <div key={item.step} className="flex gap-4 py-4 first:pt-0 last:pb-0">
                  <span className="neu-inset flex size-7 shrink-0 items-center justify-center rounded-lg font-mono text-xs font-semibold text-primary">
                    {item.step}
                  </span>
                  <div className="space-y-1">
                    <h2 className="font-display text-base font-semibold text-foreground">{item.title}</h2>
                    <p className="text-xs leading-relaxed text-muted-foreground">{item.detail}</p>
                  </div>
                </div>
              ))}
            </div>
          </div>
        </section>

        {/* Capabilities */}
        <section className="grid gap-5 sm:grid-cols-2 lg:grid-cols-4">
          {CAPABILITIES.map((cap) => {
            const Icon = cap.icon
            return (
              <div key={cap.title} className="glass-card rounded-2xl p-5">
                <span className="neu-btn-soft inline-flex size-9 items-center justify-center rounded-xl text-primary">
                  <Icon className="size-4" />
                </span>
                <h2 className="font-display mt-4 text-base font-semibold text-foreground">{cap.title}</h2>
                <p className="mt-1.5 text-xs leading-relaxed text-muted-foreground">{cap.description}</p>
              </div>
            )
          })}
        </section>
      </main>
    </div>
  )
}
