'use client'

import { FileText, Upload, X } from 'lucide-react'
import { type DragEvent, useRef, useState } from 'react'
import { ACCEPTED_SCAN_ACCEPT } from '@/lib/neurolens/config'
import { cn } from '@/lib/utils'

type ScanUploadDropzoneProps = {
  pendingFile: File | null
  onFileSelected: (file: File) => void
  onClearFile: () => void
}

function formatFileSize(bytes: number): string {
  if (bytes < 1024 * 1024) return `${Math.max(1, Math.round(bytes / 1024))} KB`
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`
}

export function ScanUploadDropzone({ pendingFile, onFileSelected, onClearFile }: ScanUploadDropzoneProps) {
  const inputRef = useRef<HTMLInputElement>(null)
  const [isDragging, setIsDragging] = useState(false)

  function selectFirstFile(files: FileList | null) {
    const file = files?.[0]
    if (file) onFileSelected(file)
  }

  function handleDrop(event: DragEvent<HTMLDivElement>) {
    event.preventDefault()
    setIsDragging(false)
    selectFirstFile(event.dataTransfer.files)
  }

  if (pendingFile) {
    return (
      <div className="flex items-center gap-4 rounded-xl border border-border-strong bg-background p-4">
        <span className="grid size-10 shrink-0 place-items-center rounded-lg bg-surface-raised">
          <FileText className="size-5" aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium">{pendingFile.name}</p>
          <p className="font-mono text-sm text-muted-foreground">{formatFileSize(pendingFile.size)}</p>
        </div>
        <button
          type="button"
          onClick={onClearFile}
          aria-label="Remove selected file"
          className="grid size-9 place-items-center rounded-lg text-muted-foreground transition-colors hover:bg-surface-raised hover:text-foreground"
        >
          <X className="size-4" aria-hidden />
        </button>
      </div>
    )
  }

  return (
    <div
      onDragOver={(event) => {
        event.preventDefault()
        setIsDragging(true)
      }}
      onDragLeave={() => setIsDragging(false)}
      onDrop={handleDrop}
      className={cn(
        'flex flex-col items-center rounded-xl border border-dashed px-6 py-10 text-center transition-colors',
        isDragging ? 'border-foreground/60 bg-surface-raised' : 'border-border-strong hover:bg-surface-raised/50',
      )}
    >
      <span className="grid size-11 place-items-center rounded-lg bg-surface-raised">
        <Upload className="size-5" aria-hidden />
      </span>
      <p className="mt-4 text-base font-medium">Drop a T1 NIfTI volume or axial slice</p>
      <p className="mt-1 text-sm text-muted-foreground">.nii, .nii.gz, .png, .jpg</p>
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className="mt-5 inline-flex h-9 items-center rounded-lg border border-border-strong px-4 text-sm font-medium transition-colors hover:bg-surface-raised"
      >
        Browse files
      </button>
      <input
        ref={inputRef}
        type="file"
        accept={ACCEPTED_SCAN_ACCEPT}
        tabIndex={-1}
        aria-hidden
        className="sr-only"
        onChange={(event) => {
          selectFirstFile(event.target.files)
          event.target.value = ''
        }}
      />
    </div>
  )
}
