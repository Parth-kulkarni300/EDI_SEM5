'use client'

import { Eye, Layers, Pause, Play, RotateCcw, Sparkles } from 'lucide-react'
import { useEffect, useRef, useState } from 'react'
import * as THREE from 'three'
import { OrbitControls } from 'three/examples/jsm/controls/OrbitControls.js'
import { DRACOLoader } from 'three/examples/jsm/loaders/DRACOLoader.js'
import { GLTFLoader } from 'three/examples/jsm/loaders/GLTFLoader.js'
import type { Diagnosis, SaliencySummary } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

type Brain3DViewerProps = {
  verdict: Diagnosis
  probPdPct: number
  saliency: SaliencySummary | null
  prepSrc?: string
  overlaySrc?: string
}

type CameraPreset = 'free' | 'left' | 'front' | 'top' | 'midbrain'
type CortexViewMode = 'solid' | 'xray' | 'split'

const PRESET_POSITIONS: Record<Exclude<CameraPreset, 'free'>, [number, number, number]> = {
  left: [-4.4, 0.25, 0.35],
  front: [0, 0.25, 4.5],
  top: [0, 4.6, 0.08],
  midbrain: [-2.1, 0.15, 2.2],
}

// Anatomical Z-Anatomy node IDs inside brain.glb
const SUBSTANTIA_NIGRA_IDS = new Set([344, 345, 346, 347]) // Substantia nigra & Subthalamic nucleus (.l/.r)
const MIDBRAIN_IDS = new Set([201, 202, 34, 292, 293]) // Midbrain, Aqueduct, Red nucleus
const BASAL_GANGLIA_IDS = new Set([49, 50, 325, 326, 114, 115, 116, 117]) // Caudate, Putamen, Globus Pallidus

const HIDDEN_CATEGORIES = new Set([
  'arteries',
  'veins_sinuses',
  'cranial_nerves',
  'meninges_dura',
  'tracts',
  'white_matter',
  'ventricles',
])

type TaggedMesh = {
  mesh: THREE.Mesh
  cat: string
  side: string
  nodeId: number | null
  label: string
}

type ManifestNode = {
  id: number
  name: string
  label?: string
  category?: string
}

export function Brain3DViewer({ verdict, probPdPct, saliency }: Brain3DViewerProps) {
  const mountRef = useRef<HTMLDivElement | null>(null)
  const controlsRef = useRef<OrbitControls | null>(null)
  const cameraRef = useRef<THREE.PerspectiveCamera | null>(null)
  const taggedMeshesRef = useRef<TaggedMesh[]>([])
  const glowGroupRef = useRef<THREE.Group | null>(null)

  const isParkinsonsDetected = verdict === 'PD' || probPdPct >= 46
  const [autoRotate, setAutoRotate] = useState(true)
  const [viewMode, setViewMode] = useState<CortexViewMode>(isParkinsonsDetected ? 'xray' : 'solid')
  const [showGradcam, setShowGradcam] = useState(true)
  const [activePreset, setActivePreset] = useState<CameraPreset>('free')
  const [isLoaded, setIsLoaded] = useState(false)
  const [hoveredPart, setHoveredPart] = useState<string | null>(null)

  const peakRegion = saliency?.peak_region ?? 'Substantia Nigra (SNpc) & Midbrain'
  const midbrainFocus = saliency?.midbrain_focus_pct ?? 60
  const basalFocus = saliency?.basal_ganglia_pct ?? 25

  // Keep viewMode synced when a new prediction arrives
  useEffect(() => {
    setViewMode(isParkinsonsDetected ? 'xray' : 'solid')
  }, [isParkinsonsDetected])

  useEffect(() => {
    const container = mountRef.current
    if (!container) return

    let disposed = false
    const width = container.clientWidth || 680
    const height = container.clientHeight || 480

    const scene = new THREE.Scene()
    const camera = new THREE.PerspectiveCamera(36, width / height, 0.05, 100)
    camera.position.set(-3.4, 0.85, 2.95)
    cameraRef.current = camera

    const renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, powerPreference: 'high-performance' })
    renderer.setSize(width, height)
    renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    renderer.setClearColor(0x000000, 0)
    renderer.toneMapping = THREE.ACESFilmicToneMapping
    renderer.toneMappingExposure = 1.05
    container.innerHTML = ''
    container.appendChild(renderer.domElement)

    const controls = new OrbitControls(camera, renderer.domElement)
    controls.enableDamping = true
    controls.dampingFactor = 0.06
    controls.enablePan = false
    controls.minDistance = 2.0
    controls.maxDistance = 7.5
    controls.autoRotate = true
    controls.autoRotateSpeed = 0.75
    controlsRef.current = controls

    // Studio medical 3-point lighting matching high-end anatomical renders
    scene.add(new THREE.HemisphereLight(0xfff1eb, 0x1e293b, 0.85))
    const keyLight = new THREE.DirectionalLight(0xfff7f2, 1.55)
    keyLight.position.set(4.5, 6.5, 5.5)
    scene.add(keyLight)

    const fillLight = new THREE.DirectionalLight(0xdbeafe, 0.75)
    fillLight.position.set(-5.5, 2.0, 3.0)
    scene.add(fillLight)

    const rimLight = new THREE.DirectionalLight(0x7dd3fc, 0.85)
    rimLight.position.set(-2.5, 3.0, -6.5)
    scene.add(rimLight)

    const underLight = new THREE.DirectionalLight(0xfda4af, 0.35)
    underLight.position.set(2.0, -4.5, -2.5)
    scene.add(underLight)

    const modelGroup = new THREE.Group()
    scene.add(modelGroup)

    const glowGroup = new THREE.Group()
    glowGroupRef.current = glowGroup
    scene.add(glowGroup)

    const raycaster = new THREE.Raycaster()
    const pointer = new THREE.Vector2()

    async function loadSpecimen() {
      try {
        const manifestRes = await fetch('/models/manifest.json')
        const manifestJson = manifestRes.ok ? await manifestRes.json() : { nodes: [] }
        const labelMap = new Map<number, string>()
        for (const n of (manifestJson.nodes ?? []) as ManifestNode[]) {
          labelMap.set(n.id, n.label || n.name)
        }

        const dracoLoader = new DRACOLoader()
        dracoLoader.setDecoderPath('/draco/gltf/')

        const gltfLoader = new GLTFLoader()
        gltfLoader.setDRACOLoader(dracoLoader)

        gltfLoader.load(
          '/models/brain.glb',
          (gltf) => {
            if (disposed) return

            const collected: TaggedMesh[] = []
            const coreBox = new THREE.Box3()
            let hasCore = false

            gltf.scene.traverse((obj) => {
              if (!(obj instanceof THREE.Mesh)) return
              const ex = obj.userData?.bx_cat != null ? obj.userData : obj.parent?.userData || {}
              const cat = String(ex.bx_cat || 'other')
              const nodeId = ex.bx_id != null ? Number(ex.bx_id) : null
              const side = String(ex.bx_side || 'median')
              const isCore = ex.bx_core === 1 || ex.bx_core === true

              if (HIDDEN_CATEGORIES.has(cat)) {
                obj.visible = false
                return
              }

              // Create realistic anatomical PBR materials per region
              let colorHex = 0xe9bfb4 // Natural sculpted living cortex (warm pink-peach)
              let roughness = 0.44
              let clearcoat = 0.24
              if (cat === 'cerebellum') {
                colorHex = 0xdfb2a8
                roughness = 0.5
              } else if (cat === 'brainstem') {
                colorHex = 0xe8d5cc
                roughness = 0.48
              } else if (cat === 'diencephalon' || cat === 'deep_grey') {
                colorHex = 0xd6b4aa
                roughness = 0.42
              }

              const mat = new THREE.MeshPhysicalMaterial({
                color: colorHex,
                roughness,
                metalness: 0.02,
                clearcoat,
                clearcoatRoughness: 0.35,
                sheen: 0.35,
                sheenColor: new THREE.Color(0xffded6),
                transparent: false,
                opacity: 1,
                side: THREE.FrontSide,
              })
              obj.material = mat

              const label = (nodeId != null && labelMap.get(nodeId)) || obj.name || cat
              collected.push({ mesh: obj, cat, side, nodeId, label })

              if (isCore) {
                coreBox.expandByObject(obj)
                hasCore = true
              }
            })

            if (!hasCore) coreBox.setFromObject(gltf.scene)
            const center = coreBox.getCenter(new THREE.Vector3())
            gltf.scene.position.sub(center)

            const radius = coreBox.getBoundingSphere(new THREE.Sphere()).radius || 1
            modelGroup.scale.setScalar(1.45 / radius)
            modelGroup.rotation.y = Math.PI
            modelGroup.add(gltf.scene)

            taggedMeshesRef.current = collected

            // Locate Substantia Nigra centroid for subtle internal focal halo when PD is detected
            const snBox = new THREE.Box3()
            let foundSn = false
            for (const item of collected) {
              if (item.nodeId != null && SUBSTANTIA_NIGRA_IDS.has(item.nodeId)) {
                item.mesh.updateWorldMatrix(true, false)
                snBox.expandByObject(item.mesh)
                foundSn = true
              }
            }
            if (foundSn) {
              const snCenter = snBox.getCenter(new THREE.Vector3())
              const halo = new THREE.Mesh(
                new THREE.SphereGeometry(0.24, 24, 24),
                new THREE.MeshBasicMaterial({
                  color: 0xff2e3b,
                  transparent: true,
                  opacity: 0.24,
                  blending: THREE.AdditiveBlending,
                  depthWrite: false,
                }),
              )
              halo.position.copy(snCenter)
              glowGroup.add(halo)
            }

            setIsLoaded(true)
            dracoLoader.dispose()
          },
          undefined,
          () => {
            setIsLoaded(true)
          },
        )
      } catch {
        setIsLoaded(true)
      }
    }

    void loadSpecimen()

    const handlePointerMove = (e: PointerEvent) => {
      const rect = renderer.domElement.getBoundingClientRect()
      pointer.x = ((e.clientX - rect.left) / rect.width) * 2 - 1
      pointer.y = -((e.clientY - rect.top) / rect.height) * 2 + 1
      raycaster.setFromCamera(pointer, camera)
      const visibleMeshes = taggedMeshesRef.current.filter((t) => t.mesh.visible).map((t) => t.mesh)
      const hits = raycaster.intersectObjects(visibleMeshes, false)
      if (hits.length > 0) {
        const hitMesh = hits[0].object
        const found = taggedMeshesRef.current.find((t) => t.mesh === hitMesh)
        setHoveredPart(found ? found.label : null)
      } else {
        setHoveredPart(null)
      }
    }
    renderer.domElement.addEventListener('pointermove', handlePointerMove)

    let frameId = 0
    const clock = new THREE.Clock()

    const animate = () => {
      frameId = requestAnimationFrame(animate)
      const t = clock.getElapsedTime()
      if (glowGroup.visible && glowGroup.children.length > 0) {
        const pulse = 1 + Math.sin(t * 2.6) * 0.12
        glowGroup.children[0].scale.setScalar(pulse)
      }
      controls.update()
      renderer.render(scene, camera)
    }
    animate()

    const handleResize = () => {
      if (!container) return
      const nw = container.clientWidth || 680
      const nh = container.clientHeight || 480
      camera.aspect = nw / nh
      camera.updateProjectionMatrix()
      renderer.setSize(nw, nh)
    }
    window.addEventListener('resize', handleResize)

    return () => {
      disposed = true
      renderer.domElement.removeEventListener('pointermove', handlePointerMove)
      window.removeEventListener('resize', handleResize)
      cancelAnimationFrame(frameId)
      controls.dispose()
      renderer.dispose()
    }
  }, [])

  // Apply Grad-CAM affected-region colors + X-Ray / Split hemisphere mode reactively
  useEffect(() => {
    if (!isLoaded) return

    for (const { mesh, cat, side, nodeId } of taggedMeshesRef.current) {
      const mat = mesh.material as THREE.MeshPhysicalMaterial
      const isCortex = cat === 'cortex'
      const isCerebellum = cat === 'cerebellum'
      const isBrainstem = cat === 'brainstem'

      // Visibility & opacity for cortex cutaway/X-ray so internal Grad-CAM regions shine cleanly
      if (viewMode === 'split' && side === 'left' && isCortex) {
        mesh.visible = false
      } else {
        mesh.visible = true
      }

      if (viewMode === 'xray' && (isCortex || isCerebellum)) {
        mat.transparent = true
        mat.opacity = isCortex ? 0.22 : 0.3
        mat.depthWrite = false
      } else {
        mat.transparent = false
        mat.opacity = 1.0
        mat.depthWrite = true
      }

      // Reset to pure anatomical colors first
      let baseColor = 0xe9bfb4
      if (isCerebellum) baseColor = 0xdfb2a8
      else if (isBrainstem) baseColor = 0xe8d5cc
      else if (cat === 'diencephalon' || cat === 'deep_grey') baseColor = 0xd6b4aa

      mat.color.setHex(baseColor)
      mat.emissive.setHex(0x000000)
      mat.emissiveIntensity = 0

      // Only highlight Parkinson's-affected anatomical structures with Grad-CAM colors when PD is detected
      if (isParkinsonsDetected && showGradcam && nodeId != null) {
        if (SUBSTANTIA_NIGRA_IDS.has(nodeId)) {
          // Peak Grad-CAM Red/Crimson on Substantia Nigra
          mat.color.setHex(0xff2a3c)
          mat.emissive.setHex(0xef4444)
          mat.emissiveIntensity = 0.85
          mat.transparent = false
          mat.opacity = 1
          mat.depthWrite = true
        } else if (MIDBRAIN_IDS.has(nodeId) && midbrainFocus >= 20) {
          // High Grad-CAM Orange on Midbrain / Red Nucleus
          mat.color.setHex(0xf97316)
          mat.emissive.setHex(0xea580c)
          mat.emissiveIntensity = 0.48
          mat.transparent = false
          mat.opacity = 1
          mat.depthWrite = true
        } else if (BASAL_GANGLIA_IDS.has(nodeId) && basalFocus >= 12) {
          // Moderate Grad-CAM Amber/Yellow on Putamen / Caudate / Globus Pallidus
          mat.color.setHex(0xfacc15)
          mat.emissive.setHex(0xd97706)
          mat.emissiveIntensity = 0.35
          mat.transparent = false
          mat.opacity = 1
          mat.depthWrite = true
        }
      }

      mat.needsUpdate = true
    }

    if (glowGroupRef.current) {
      glowGroupRef.current.visible = isParkinsonsDetected && showGradcam && viewMode !== 'solid'
    }
  }, [isLoaded, viewMode, showGradcam, isParkinsonsDetected, midbrainFocus, basalFocus])

  useEffect(() => {
    if (controlsRef.current) {
      controlsRef.current.autoRotate = autoRotate
    }
  }, [autoRotate])

  function applyPreset(preset: CameraPreset) {
    setActivePreset(preset)
    if (preset === 'free') {
      setAutoRotate(true)
      if (cameraRef.current && controlsRef.current) {
        cameraRef.current.position.set(-3.4, 0.85, 2.95)
        controlsRef.current.target.set(0, 0, 0)
        controlsRef.current.update()
      }
      return
    }
    setAutoRotate(false)
    if (preset === 'midbrain' && isParkinsonsDetected) {
      setViewMode('split')
    }
    const [x, y, z] = PRESET_POSITIONS[preset]
    if (cameraRef.current && controlsRef.current) {
      cameraRef.current.position.set(x, y, z)
      controlsRef.current.target.set(0, 0, 0)
      controlsRef.current.update()
    }
  }

  return (
    <div className="space-y-4">
      <div className="flex flex-wrap items-center justify-between gap-2.5">
        <div className="flex flex-wrap items-center gap-1 rounded-xl border border-white/10 bg-slate-950/50 p-1">
          {(
            [
              ['free', '360° Free'],
              ['left', 'Sagittal'],
              ['front', 'Coronal'],
              ['top', 'Axial'],
              ['midbrain', 'Midbrain Cutaway'],
            ] as const
          ).map(([key, label]) => (
            <button
              key={key}
              type="button"
              onClick={() => applyPreset(key)}
              className={cn(
                'rounded-lg px-2.5 py-1.5 text-xs font-medium transition-all',
                activePreset === key
                  ? 'bg-sky-400 text-slate-950 shadow-sm'
                  : 'text-slate-300 hover:bg-white/10 hover:text-white',
              )}
            >
              {label}
            </button>
          ))}
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <div className="inline-flex rounded-xl border border-white/10 bg-slate-950/50 p-0.5">
            {(
              [
                ['solid', 'Solid Brain', Eye],
                ['xray', 'X-Ray Interior', Sparkles],
                ['split', 'Hemisphere Cut', Layers],
              ] as const
            ).map(([modeKey, label, Icon]) => (
              <button
                key={modeKey}
                type="button"
                onClick={() => setViewMode(modeKey)}
                className={cn(
                  'inline-flex items-center gap-1 rounded-lg px-2.5 py-1 text-xs font-medium transition',
                  viewMode === modeKey
                    ? 'bg-white/15 text-white'
                    : 'text-slate-400 hover:text-slate-200',
                )}
              >
                <Icon className="size-3" />
                {label}
              </button>
            ))}
          </div>

          <button
            type="button"
            onClick={() => setShowGradcam((v) => !v)}
            className={cn(
              'inline-flex items-center gap-1.5 rounded-xl border px-2.5 py-1.5 text-xs font-medium transition',
              showGradcam && isParkinsonsDetected
                ? 'border-rose-400/45 bg-rose-500/15 text-rose-200'
                : 'border-white/10 bg-slate-950/40 text-slate-300',
            )}
          >
            <Sparkles className="size-3.5" />
            Grad-CAM
          </button>

          <button
            type="button"
            onClick={() => setAutoRotate((v) => !v)}
            className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-slate-950/40 px-2.5 py-1.5 text-xs font-medium text-slate-200 hover:bg-white/10"
            title={autoRotate ? 'Pause rotation' : 'Resume rotation'}
          >
            {autoRotate ? <Pause className="size-3.5 text-sky-400" /> : <Play className="size-3.5 text-sky-400" />}
          </button>
        </div>
      </div>

      <div className="relative h-[470px] w-full overflow-hidden rounded-2xl border border-white/15 bg-[radial-gradient(circle_at_center,rgba(14,116,144,0.28)_0%,rgba(6,13,31,0.96)_76%)]">
        <div ref={mountRef} className="h-full w-full cursor-grab active:cursor-grabbing" />

        {!isLoaded ? (
          <div className="pointer-events-none absolute inset-0 flex flex-col items-center justify-center gap-2 text-xs text-slate-300">
            <div className="size-6 animate-spin rounded-full border-2 border-sky-400 border-t-transparent" />
            Loading studio-grade Z-Anatomy 3D human brain…
          </div>
        ) : null}

        <div className="pointer-events-none absolute left-4 top-4 flex flex-col gap-2">
          <div className="inline-flex items-center gap-2 rounded-full border border-white/15 bg-slate-950/75 px-3 py-1.5 text-xs backdrop-blur-md">
            <span
              className={cn(
                'size-2 rounded-full',
                isParkinsonsDetected ? 'bg-rose-500 animate-pulse' : 'bg-teal-400',
              )}
            />
            <span className="font-medium text-slate-100">
              {isParkinsonsDetected
                ? `PD Affected Focus: ${peakRegion}`
                : 'Healthy Brain — No Parkinson’s Affected Area'}
            </span>
          </div>

          {hoveredPart ? (
            <div className="inline-flex w-fit items-center gap-2 rounded-full border border-sky-400/30 bg-slate-950/75 px-3 py-1 font-mono text-[11px] text-sky-200 backdrop-blur-md">
              Structure: {hoveredPart}
            </div>
          ) : null}
        </div>

        <div className="pointer-events-none absolute bottom-4 left-4 right-4 flex flex-wrap items-center justify-between gap-2 text-xs text-slate-300">
          <div className="flex flex-wrap items-center gap-3 rounded-xl border border-white/10 bg-slate-950/75 px-3 py-1.5 backdrop-blur-md">
            {isParkinsonsDetected ? (
              <>
                <span className="flex items-center gap-1.5">
                  <span className="size-2.5 rounded-full bg-rose-500" /> Substantia Nigra (Peak)
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="size-2.5 rounded-full bg-orange-500" /> Midbrain
                </span>
                <span className="flex items-center gap-1.5">
                  <span className="size-2.5 rounded-full bg-yellow-400" /> Basal Ganglia
                </span>
              </>
            ) : (
              <span className="flex items-center gap-1.5">
                <span className="size-2.5 rounded-full bg-[#e9bfb4]" /> Intact Anatomical Brain Tissue
              </span>
            )}
          </div>
          <span className="inline-flex items-center gap-1.5 rounded-xl border border-white/10 bg-slate-950/75 px-3 py-1.5 backdrop-blur-md">
            <RotateCcw className="size-3 text-sky-400" /> Drag to rotate 360° · Hover structures
          </span>
        </div>
      </div>
    </div>
  )
}
