import type { RegionEvidence } from '@/lib/neurolens/interpretation'
import type { PatientProfile, Prediction } from '@/lib/neurolens/types'

type ClinicalPrintReportProps = {
  prediction: Prediction
  patient: PatientProfile | null
  summary: string
  regions: RegionEvidence[] | null
  midbrainFocusPct: number | null
  alignmentLabel: string
}

export function ClinicalPrintReport({
  prediction,
  patient,
  summary,
  regions,
  midbrainFocusPct,
  alignmentLabel,
}: ClinicalPrintReportProps) {
  const isPd = prediction.verdict === 'PD'
  const generatedAt = new Date().toLocaleString()
  const reportId = `NL-${prediction.subjectId.slice(0, 8).toUpperCase().replace(/[^A-Z0-9]/g, '') || 'MRI'}-${new Date().getFullYear()}`

  return (
    <div className="hidden bg-white text-slate-900 print:block">
      {/* Formal Clinical Header */}
      <div className="flex items-start justify-between border-b-2 border-slate-900 pb-4">
        <div>
          <p className="text-xs font-semibold uppercase tracking-widest text-blue-700">
            NeuroLens AI · Neuroimaging Decision Support
          </p>
          <h1 className="mt-1 text-2xl font-bold tracking-tight text-slate-950">
            Clinical Brain MRI Screening &amp; Explainability Report
          </h1>
          <p className="mt-0.5 text-xs text-slate-600">
            2.5D ConvNeXt-Tiny Classification · Multi-Scale Stage 3+4 Grad-CAM++ Saliency Attribution
          </p>
        </div>
        <div className="text-right font-mono text-xs text-slate-700">
          <p>
            <strong>Report ID:</strong> {reportId}
          </p>
          <p>
            <strong>Date:</strong> {generatedAt}
          </p>
          <p>
            <strong>Modality:</strong> Structural T1 MRI
          </p>
        </div>
      </div>

      {/* Patient & Scan Identification */}
      <div className="mt-5 grid grid-cols-3 gap-4 rounded-lg border border-slate-300 bg-slate-50 p-3.5 text-xs">
        <div>
          <p className="font-semibold uppercase text-slate-500">Patient / Reference</p>
          <p className="mt-0.5 font-semibold text-slate-900">{patient?.name || prediction.subjectId}</p>
          {patient?.email ? <p className="text-slate-600">{patient.email}</p> : null}
        </div>
        <div>
          <p className="font-semibold uppercase text-slate-500">Scan Identifier</p>
          <p className="mt-0.5 font-mono text-slate-900">{prediction.subjectId}</p>
          <p className="text-slate-600">Slices Evaluated: {prediction.slicesCount}</p>
        </div>
        <div>
          <p className="font-semibold uppercase text-slate-500">Primary Classification</p>
          <p className={`mt-0.5 font-bold ${isPd ? 'text-rose-700' : 'text-emerald-700'}`}>
            {isPd ? "Parkinson's Disease Indicators Detected" : 'Healthy Control (Low PD Likelihood)'}
          </p>
          <p className="text-slate-600">Threshold: {(prediction.threshold * 100).toFixed(1)}%</p>
        </div>
      </div>

      {/* Section 1: Quantitative Metrics Table */}
      <div className="mt-5">
        <h2 className="border-b border-slate-300 pb-1 text-sm font-bold uppercase tracking-wider text-slate-800">
          1. Quantitative Diagnostic Metrics
        </h2>
        <table className="mt-2 w-full border-collapse text-left text-xs">
          <thead>
            <tr className="border-b border-slate-300 bg-slate-100 text-slate-700">
              <th className="p-2 font-semibold">Metric</th>
              <th className="p-2 font-semibold">Measured Value</th>
              <th className="p-2 font-semibold">Clinical Reference</th>
            </tr>
          </thead>
          <tbody className="divide-y divide-slate-200">
            <tr>
              <td className="p-2 font-medium">Parkinson’s Disease Likelihood</td>
              <td className="p-2 font-mono font-bold">{prediction.probPdPct.toFixed(1)}%</td>
              <td className="p-2 text-slate-600">
                Positive screening flag when ≥ {(prediction.threshold * 100).toFixed(1)}%
              </td>
            </tr>
            <tr>
              <td className="p-2 font-medium">Healthy Control Likelihood</td>
              <td className="p-2 font-mono">{prediction.probHcPct.toFixed(1)}%</td>
              <td className="p-2 text-slate-600">Complementary class probability</td>
            </tr>
            <tr>
              <td className="p-2 font-medium">Model Confidence</td>
              <td className="p-2 font-mono">{prediction.confidencePct.toFixed(1)}%</td>
              <td className="p-2 text-slate-600">Softmax class margin</td>
            </tr>
            <tr>
              <td className="p-2 font-medium">Midbrain / Substantia Nigra Focus</td>
              <td className="p-2 font-mono">{midbrainFocusPct !== null ? `${midbrainFocusPct}%` : 'N/A'}</td>
              <td className="p-2 text-slate-600">{alignmentLabel}</td>
            </tr>
          </tbody>
        </table>
      </div>

      {/* Section 2: Patient History & Prescription */}
      <div className="mt-5">
        <h2 className="border-b border-slate-300 pb-1 text-sm font-bold uppercase tracking-wider text-slate-800">
          2. Patient Medical History &amp; Prescription Context
        </h2>
        <div className="mt-2 rounded border border-slate-200 p-3 text-xs leading-relaxed text-slate-800">
          <p>
            <strong>Reported Symptoms / History:</strong>{' '}
            {prediction.medicalHistory || 'No prior medical notes entered during intake.'}
          </p>
          <p className="mt-1">
            <strong>Attached Prescription / Report:</strong>{' '}
            {prediction.prescriptionSummary || 'No external prescription uploaded.'}
          </p>
        </div>
      </div>

      {/* Section 3: Visual Neuroimaging Evidence */}
      <div className="mt-5">
        <h2 className="border-b border-slate-300 pb-1 text-sm font-bold uppercase tracking-wider text-slate-800">
          3. Axial Neuroimaging &amp; Layer4 Grad-CAM Evidence (Slice {prediction.currentSlice})
        </h2>
        <div className="mt-3 grid grid-cols-3 gap-4">
          <div className="rounded border border-slate-300 p-2 text-center">
            <img src={prediction.rawSrc} alt="Raw T1 Axial MRI" className="mx-auto aspect-square w-full bg-black object-contain" />
            <p className="mt-1.5 text-[11px] font-semibold text-slate-700">Raw T1 Axial Slice</p>
          </div>
          <div className="rounded border border-slate-300 p-2 text-center">
            <img src={prediction.prepSrc} alt="Skull-Stripped Brain" className="mx-auto aspect-square w-full bg-black object-contain" />
            <p className="mt-1.5 text-[11px] font-semibold text-slate-700">Skull-Stripped Parenchyma</p>
          </div>
          <div className="relative rounded border border-slate-300 p-2 text-center">
            <div className="relative mx-auto aspect-square w-full bg-black">
              <img src={prediction.prepSrc} alt="" className="absolute inset-0 h-full w-full object-contain" />
              <img src={prediction.overlaySrc} alt="Grad-CAM Saliency" className="absolute inset-0 h-full w-full object-contain opacity-85" />
            </div>
            <p className="mt-1.5 text-[11px] font-semibold text-slate-700">Layer4 Grad-CAM Heatmap</p>
          </div>
        </div>
      </div>

      {/* Section 4: Explainable AI Anatomical Reasoning */}
      <div className="mt-5">
        <h2 className="border-b border-slate-300 pb-1 text-sm font-bold uppercase tracking-wider text-slate-800">
          4. Anatomical Saliency Attribution &amp; Clinical Reasoning
        </h2>
        <p className="mt-2 text-xs leading-relaxed text-slate-800">{summary}</p>
        {regions ? (
          <table className="mt-2.5 w-full border-collapse text-left text-xs">
            <thead>
              <tr className="border-b border-slate-300 bg-slate-100 text-slate-700">
                <th className="p-2 font-semibold">Anatomical Region</th>
                <th className="p-2 font-semibold">Saliency Share</th>
                <th className="p-2 font-semibold">Intensity / Verification</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-200">
              {regions.map((reg) => (
                <tr key={reg.id}>
                  <td className="p-2 font-medium">{reg.title}</td>
                  <td className="p-2 font-mono">{reg.sharePct}%</td>
                  <td className="p-2 text-slate-700">
                    {reg.level}
                    {reg.note ? ` — ${reg.note}` : ''}
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        ) : null}
      </div>

      {/* Section 5: Clinical Disclaimer & Signature */}
      <div className="mt-6 flex items-end justify-between border-t border-slate-300 pt-4 text-[11px] text-slate-600">
        <p className="max-w-lg leading-relaxed">
          <strong>Clinical Notice:</strong> This report is generated by an assistive AI neuroimaging pipeline (2.5D
          ConvNeXt-Tiny + Stage 3+4 Grad-CAM++) for screening support and must be interpreted alongside clinical motor examination
          (MDS-UPDRS) and specialist neurological assessment.
        </p>
        <div className="w-48 border-t border-slate-400 pt-1 text-center font-medium text-slate-800">
          Reviewing Neurologist Signature
        </div>
      </div>
    </div>
  )
}
