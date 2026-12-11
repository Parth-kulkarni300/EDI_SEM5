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
      <div className="neu-inset flex items-center gap-4 rounded-2xl p-4">
        <span className="neu-btn-soft grid size-10 shrink-0 place-items-center rounded-xl text-primary">
          <FileText className="size-5" aria-hidden />
        </span>
        <div className="min-w-0 flex-1">
          <p className="truncate text-sm font-medium text-foreground">{pendingFile.name}</p>
          <p className="font-mono text-xs text-muted-foreground">{formatFileSize(pendingFile.size)}</p>
        </div>
        <button
          type="button"
          onClick={onClearFile}
          aria-label="Remove selected file"
          className="neu-btn-soft grid size-9 place-items-center rounded-xl text-muted-foreground transition hover:text-foreground"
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
        'neu-inset flex flex-col items-center rounded-2xl px-6 py-10 text-center transition-all',
        isDragging ? 'ring-2 ring-primary/40' : '',
      )}
    >
      <span className="neu-btn-soft grid size-12 place-items-center rounded-2xl text-primary">
        <Upload className="size-5" aria-hidden />
      </span>
      <p className="font-display mt-4 text-base font-semibold text-foreground">
        Drop a T1 NIfTI volume or axial slice
      </p>
      <p className="mt-1 text-xs text-muted-foreground">.nii, .nii.gz, .png, .jpg</p>
      <button
        type="button"
        onClick={() => inputRef.current?.click()}
        className="neu-btn-soft mt-5 inline-flex h-9 items-center rounded-xl px-4 text-xs font-semibold text-primary transition"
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
