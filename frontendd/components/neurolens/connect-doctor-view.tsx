'use client'

import { ExternalLink, LocateFixed, MapPin, Navigation, Phone, Search, Stethoscope } from 'lucide-react'
import { type FormEvent, useEffect, useState } from 'react'
import { fetchNearbyDoctors } from '@/lib/neurolens/api'
import type { ConnectionSettings, NearbyDoctor, NearbyDoctorsResponse, Prediction } from '@/lib/neurolens/types'

type ConnectDoctorViewProps = {
  connection: ConnectionSettings
  prediction: Prediction | null
}

export function ConnectDoctorView({ connection, prediction }: ConnectDoctorViewProps) {
  const [cityQuery, setCityQuery] = useState('')
  const [data, setData] = useState<NearbyDoctorsResponse | null>(null)
  const [isLoading, setIsLoading] = useState(false)
  const [locError, setLocError] = useState<string | null>(null)
  const [selectedDoctor, setSelectedDoctor] = useState<NearbyDoctor | null>(null)

  async function loadByCoords(lat: number, lon: number) {
    setIsLoading(true)
    setLocError(null)
    try {
      const res = await fetchNearbyDoctors(connection, { lat, lon })
      setData(res)
    } catch {
      setLocError('Could not load nearby hospitals right now. Please try searching by city.')
    } finally {
      setIsLoading(false)
    }
  }

  async function loadByCity(city: string) {
    if (!city.trim()) return
    setIsLoading(true)
    setLocError(null)
    try {
      const res = await fetchNearbyDoctors(connection, { city: city.trim() })
      setData(res)
    } catch {
      setLocError('Unable to locate that city. Try another city or allow GPS location.')
    } finally {
      setIsLoading(false)
    }
  }

  function requestLiveGps() {
    if (!navigator.geolocation) {
      setLocError('Browser geolocation is unavailable. Enter your city below instead.')
      void loadByCity('Pune')
      return
    }
    setIsLoading(true)
    setLocError(null)
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        void loadByCoords(pos.coords.latitude, pos.coords.longitude)
      },
      () => {
        setLocError('Location permission denied — showing regional specialists. Search your city anytime.')
        void loadByCity('Pune')
      },
      { enableHighAccuracy: true, timeout: 8000 },
    )
  }

  useEffect(() => {
    requestLiveGps()
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [])

  function handleCitySubmit(e: FormEvent) {
    e.preventDefault()
    void loadByCity(cityQuery)
  }

  const lat = data?.user_location.lat ?? 18.5204
  const lon = data?.user_location.lon ?? 73.8567
  const bbox = `${lon - 0.045}%2C${lat - 0.035}%2C${lon + 0.045}%2C${lat + 0.035}`
  const mapUrl = `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${lat}%2C${lon}`

  return (
    <div className="space-y-6">
      {/* Header + Live GPS Controls */}
      <div className="glass-panel flex flex-wrap items-center justify-between gap-4 rounded-2xl p-5">
        <div className="space-y-1">
          <div className="inline-flex items-center gap-2 rounded-full border border-emerald-500/30 bg-emerald-500/10 px-3 py-1 text-xs font-medium text-emerald-300">
            <MapPin className="size-3.5" />
            Real-Time Location: {data?.user_location.label ?? 'Detecting coordinates…'}
          </div>
          <h2 className="text-lg font-semibold text-slate-100">Nearby Neurologists &amp; Hospitals</h2>
          <p className="text-sm text-slate-400">
            Medical centers ordered by distance and neurology specialty, with real-time addresses and phone numbers.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={requestLiveGps}
            className="inline-flex h-10 items-center gap-2 rounded-lg bg-blue-600 px-4 text-sm font-semibold text-white transition hover:bg-blue-500"
          >
            <LocateFixed className="size-4" />
            Use Live Location
          </button>
          <form onSubmit={handleCitySubmit} className="flex items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-500" />
              <input
                type="text"
                value={cityQuery}
                onChange={(e) => setCityQuery(e.target.value)}
                placeholder="Search city or area…"
                className="glass-input h-10 w-48 rounded-lg pl-9 pr-3 text-sm"
              />
            </div>
            <button
              type="submit"
              className="h-10 rounded-lg border border-white/12 bg-white/[0.04] px-3.5 text-sm font-medium text-slate-200 hover:bg-white/[0.08]"
            >
              Find
            </button>
          </form>
        </div>
      </div>

      {locError ? (
        <div className="rounded-xl border border-amber-500/30 bg-amber-500/10 px-4 py-2.5 text-xs text-amber-200">
          {locError}
        </div>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-[1.15fr_0.85fr]">
        {/* Doctor & Hospital Cards */}
        <div className="space-y-3">
          {isLoading ? (
            <div className="space-y-3">
              {[1, 2, 3].map((i) => (
                <div key={i} className="glass-card h-32 animate-pulse rounded-2xl" />
              ))}
            </div>
          ) : (
            (data?.doctors ?? []).map((doc) => (
              <div
                key={doc.id}
                className="glass-panel flex flex-col justify-between gap-4 rounded-2xl p-5 transition hover:border-white/20 sm:flex-row sm:items-center"
              >
                <div className="space-y-1.5">
                  <div className="flex flex-wrap items-center gap-2">
                    <span className="inline-flex items-center gap-1.5 rounded-full border border-white/10 bg-white/[0.05] px-2.5 py-0.5 text-xs font-medium text-blue-300">
                      <Stethoscope className="size-3" />
                      {doc.specialty}
                    </span>
                    <span className="rounded-full border border-white/10 bg-white/[0.04] px-2.5 py-0.5 font-mono text-xs text-emerald-300">
                      {doc.distance_km} km away
                    </span>
                  </div>
                  <h3 className="text-base font-semibold text-slate-100">{doc.name}</h3>
                  <p className="text-xs font-medium text-slate-300">{doc.doctor_name}</p>
                  <p className="flex items-center gap-1.5 text-xs text-slate-400">
                    <MapPin className="size-3.5 shrink-0 text-slate-500" />
                    {doc.address}
                  </p>
                  <p className="flex items-center gap-1.5 font-mono text-xs text-blue-300">
                    <Phone className="size-3.5 shrink-0" />
                    {doc.phone.startsWith('+') || /^\d/.test(doc.phone) ? (
                      <a href={`tel:${doc.phone}`} className="underline underline-offset-4 hover:text-white">
                        {doc.phone}
                      </a>
                    ) : (
                      <span>{doc.phone}</span>
                    )}
                  </p>
                </div>

                <div className="flex shrink-0 flex-row gap-2 sm:flex-col">
                  <a
                    href={doc.maps_url}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center justify-center gap-1.5 rounded-lg border border-white/12 bg-white/[0.04] px-3.5 py-2 text-xs font-medium text-slate-200 transition hover:bg-white/[0.09]"
                  >
                    <Navigation className="size-3.5 text-blue-400" />
                    Directions
                    <ExternalLink className="size-3 opacity-60" />
                  </a>
                  <button
                    type="button"
                    onClick={() => setSelectedDoctor(doc)}
                    className="inline-flex items-center justify-center rounded-lg bg-blue-600/20 px-3.5 py-2 text-xs font-semibold text-blue-200 border border-blue-500/30 transition hover:bg-blue-600/30"
                  >
                    Consult / Share Report
                  </button>
                </div>
              </div>
            ))
          )}
        </div>

        {/* Live Map & Coordinates Card */}
        <div className="glass-panel flex flex-col gap-4 rounded-2xl p-5">
          <div className="flex items-center justify-between">
            <div>
              <h3 className="text-sm font-semibold text-slate-100">Live GPS Map</h3>
              <p className="font-mono text-xs text-slate-400">
                Lat {lat.toFixed(4)} · Lon {lon.toFixed(4)}
              </p>
            </div>
            <span className="size-2.5 rounded-full bg-emerald-400" />
          </div>
          <div className="h-[380px] w-full overflow-hidden rounded-xl border border-white/12 bg-slate-950">
            <iframe title="Live location map" src={mapUrl} className="h-full w-full border-0" loading="lazy" />
          </div>
          <p className="text-xs leading-relaxed text-slate-400">
            Export your formal PDF report from the 3D Analysis tab to share directly with your reviewing neurologist.
          </p>
        </div>
      </div>

      {selectedDoctor ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-black/75 p-4 backdrop-blur-sm"
          onClick={() => setSelectedDoctor(null)}
        >
          <div
            className="glass-panel w-full max-w-md space-y-4 rounded-2xl p-6"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 className="text-lg font-semibold text-slate-100">Connect with {selectedDoctor.name}</h3>
            <p className="text-sm text-slate-300">
              {selectedDoctor.doctor_name} ·{' '}
              <span className="font-mono text-blue-300">{selectedDoctor.distance_km} km away</span>
            </p>
            <div className="glass-card space-y-2 rounded-xl p-4 text-xs text-slate-300">
              <p>
                <strong className="text-white">Address:</strong> {selectedDoctor.address}
              </p>
              <p>
                <strong className="text-white">Phone:</strong>{' '}
                <span className="font-mono text-blue-300">{selectedDoctor.phone}</span>
              </p>
              {prediction ? (
                <p>
                  <strong className="text-white">Screening Note Ready:</strong> {prediction.probPdPct}% PD likelihood (
                  {prediction.saliencySummary?.peak_region ?? 'Midbrain focus'})
                </p>
              ) : null}
            </div>
            <div className="flex justify-end gap-2 pt-2">
              <button
                type="button"
                onClick={() => setSelectedDoctor(null)}
                className="rounded-lg border border-white/12 px-4 py-2 text-xs font-medium text-slate-300 hover:bg-white/10"
              >
                Close
              </button>
              <a
                href={selectedDoctor.maps_url}
                target="_blank"
                rel="noreferrer"
                className="rounded-lg bg-blue-600 px-4 py-2 text-xs font-semibold text-white hover:bg-blue-500"
              >
                Open in Google Maps
              </a>
            </div>
          </div>
        </div>
      ) : null}
    </div>
  )
}
