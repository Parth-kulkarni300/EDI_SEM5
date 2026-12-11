'use client'

import { ExternalLink, Globe, LocateFixed, MapPin, Navigation, Phone, Search, Stethoscope } from 'lucide-react'
import { type FormEvent, useEffect, useState } from 'react'
import { fetchNearbyDoctors } from '@/lib/neurolens/api'
import type { ConnectionSettings, NearbyDoctor, NearbyDoctorsResponse, Prediction } from '@/lib/neurolens/types'
import { cn } from '@/lib/utils'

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
  const [focusedDoctor, setFocusedDoctor] = useState<NearbyDoctor | null>(null)
  const [onlyParkinsons, setOnlyParkinsons] = useState(false)

  async function loadDoctors(params: { lat?: number; lon?: number; city?: string }) {
    setIsLoading(true)
    setLocError(null)
    try {
      const res = await fetchNearbyDoctors(connection, params)
      setData(res)
      setFocusedDoctor(res.doctors[0] ?? null)
    } catch {
      setLocError('Could not load nearby specialists right now. Try searching by city name.')
    } finally {
      setIsLoading(false)
    }
  }

  function requestLiveGps() {
    if (!navigator.geolocation) {
      setLocError('Browser GPS unavailable — locating via network IP. Search your city anytime.')
      void loadDoctors({})
      return
    }
    setIsLoading(true)
    setLocError(null)
    navigator.geolocation.getCurrentPosition(
      (pos) => {
        void loadDoctors({ lat: pos.coords.latitude, lon: pos.coords.longitude })
      },
      () => {
        setLocError('GPS permission declined — detected approximate area via network. Allow GPS or enter city below.')
        void loadDoctors({})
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
    if (cityQuery.trim()) {
      void loadDoctors({ city: cityQuery.trim() })
    }
  }

  const allDoctors = data?.doctors ?? []
  const filteredDoctors = onlyParkinsons
    ? allDoctors.filter((d) => d.is_parkinson_focus || d.is_neuro_priority)
    : allDoctors

  const mapLat = focusedDoctor?.lat ?? data?.user_location.lat ?? 18.5204
  const mapLon = focusedDoctor?.lon ?? data?.user_location.lon ?? 73.8567
  const bbox = `${mapLon - 0.04}%2C${mapLat - 0.03}%2C${mapLon + 0.04}%2C${mapLat + 0.03}`
  const mapUrl = `https://www.openstreetmap.org/export/embed.html?bbox=${bbox}&layer=mapnik&marker=${mapLat}%2C${mapLon}`

  return (
    <div className="space-y-6">
      {/* Header + Live GPS Controls */}
      <div className="glass-panel flex flex-wrap items-center justify-between gap-4 rounded-3xl p-6">
        <div className="space-y-1.5">
          <div className="neu-inset inline-flex items-center gap-2 rounded-full px-3 py-1 text-xs font-semibold text-primary">
            <MapPin className="size-3.5" />
            Live Location: {data?.user_location.label ?? 'Detecting coordinates…'}
          </div>
          <h2 className="font-display text-xl font-semibold text-foreground">
            Parkinson’s &amp; Movement Disorder Specialists
          </h2>
          <p className="text-sm text-muted-foreground">
            Prioritizes dedicated Parkinson’s clinics, movement disorder neurologists, and neurology hospitals near you.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2.5">
          <button
            type="button"
            onClick={requestLiveGps}
            className="neu-btn-primary inline-flex h-10 items-center gap-2 rounded-xl px-4 text-sm font-semibold transition"
          >
            <LocateFixed className="size-4" />
            Use Live GPS
          </button>
          <form onSubmit={handleCitySubmit} className="flex items-center gap-2">
            <div className="relative">
              <Search className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-muted-foreground" />
              <input
                type="text"
                value={cityQuery}
                onChange={(e) => setCityQuery(e.target.value)}
                placeholder="Enter city or area…"
                className="glass-input h-10 w-48 rounded-xl pl-9 pr-3 text-sm"
              />
            </div>
            <button
              type="submit"
              className="neu-btn-soft h-10 rounded-xl px-4 text-sm font-semibold text-foreground transition"
            >
              Find
            </button>
          </form>
        </div>
      </div>

      {/* Filter & Google Maps Parkinson's Directory Bar */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="neu-inset inline-flex rounded-2xl p-1">
          <button
            type="button"
            onClick={() => setOnlyParkinsons(false)}
            className={cn(
              'rounded-xl px-3.5 py-1.5 text-xs font-semibold transition',
              !onlyParkinsons ? 'neu-btn-primary' : 'text-muted-foreground hover:text-foreground',
            )}
          >
            All Ranked Centers ({allDoctors.length})
          </button>
          <button
            type="button"
            onClick={() => setOnlyParkinsons(true)}
            className={cn(
              'rounded-xl px-3.5 py-1.5 text-xs font-semibold transition',
              onlyParkinsons ? 'neu-btn-primary' : 'text-muted-foreground hover:text-foreground',
            )}
          >
            Parkinson’s / Neurology Only (
            {allDoctors.filter((d) => d.is_parkinson_focus || d.is_neuro_priority).length})
          </button>
        </div>

        {data?.google_maps_parkinson_url ? (
          <a
            href={data.google_maps_parkinson_url}
            target="_blank"
            rel="noreferrer"
            className="neu-btn-soft inline-flex items-center gap-2 rounded-xl px-4 py-2 text-xs font-semibold text-primary transition"
          >
            <ExternalLink className="size-3.5" />
            Open Verified Parkinson’s Neurologists in Google Maps
          </a>
        ) : null}
      </div>

      {locError ? (
        <div className="rounded-2xl border border-warning/30 bg-warning/10 px-4 py-2.5 text-xs font-medium text-warning">
          {locError}
        </div>
      ) : null}

      <div className="grid gap-6 lg:grid-cols-[1.15fr_0.85fr]">
        {/* Doctor & Hospital Cards */}
        <div className="space-y-4">
          {isLoading ? (
            <div className="space-y-4">
              {[1, 2, 3].map((i) => (
                <div key={i} className="glass-card h-32 animate-pulse rounded-3xl" />
              ))}
            </div>
          ) : filteredDoctors.length === 0 ? (
            <div className="glass-panel rounded-3xl p-6 text-sm text-muted-foreground">
              No dedicated neurology-tagged OSM entries found in this filter. Switch to{' '}
              <strong className="text-foreground">All Ranked Centers</strong> or open the Google Maps Parkinson’s
              directory above.
            </div>
          ) : (
            filteredDoctors.map((doc) => {
              const isFocused = focusedDoctor?.id === doc.id
              return (
                <div
                  key={doc.id}
                  onClick={() => setFocusedDoctor(doc)}
                  className={cn(
                    'glass-panel flex cursor-pointer flex-col justify-between gap-4 rounded-3xl p-5 transition sm:flex-row sm:items-center',
                    isFocused && 'ring-2 ring-primary/40',
                  )}
                >
                  <div className="space-y-1.5">
                    <div className="flex flex-wrap items-center gap-2">
                      <span
                        className={cn(
                          'neu-inset inline-flex items-center gap-1.5 rounded-full px-2.5 py-0.5 text-xs font-semibold',
                          doc.is_parkinson_focus ? 'text-primary' : 'text-muted-foreground',
                        )}
                      >
                        <Stethoscope className="size-3" />
                        {doc.specialty}
                      </span>
                      <span className="neu-inset rounded-full px-2.5 py-0.5 font-mono text-xs font-medium text-success">
                        {doc.distance_km} km away
                      </span>
                    </div>
                    <h3 className="font-display text-lg font-semibold text-foreground">{doc.name}</h3>
                    <p className="text-xs font-medium text-foreground/85">{doc.doctor_name}</p>
                    <p className="flex items-center gap-1.5 text-xs text-muted-foreground">
                      <MapPin className="size-3.5 shrink-0 text-primary" />
                      {doc.address}
                    </p>
                    <div className="flex flex-wrap items-center gap-3">
                      <p className="flex items-center gap-1.5 font-mono text-xs font-medium text-primary">
                        <Phone className="size-3.5 shrink-0" />
                        {doc.phone.startsWith('+') || /^\d/.test(doc.phone) ? (
                          <a
                            href={`tel:${doc.phone}`}
                            onClick={(e) => e.stopPropagation()}
                            className="underline underline-offset-4 hover:opacity-75"
                          >
                            {doc.phone}
                          </a>
                        ) : (
                          <span>{doc.phone}</span>
                        )}
                      </p>
                      {doc.website ? (
                        <a
                          href={doc.website}
                          target="_blank"
                          rel="noreferrer"
                          onClick={(e) => e.stopPropagation()}
                          className="inline-flex items-center gap-1 text-xs font-medium text-primary underline underline-offset-4"
                        >
                          <Globe className="size-3" />
                          Website
                        </a>
                      ) : null}
                    </div>
                  </div>

                  <div className="flex shrink-0 flex-row gap-2 sm:flex-col" onClick={(e) => e.stopPropagation()}>
                    <a
                      href={doc.maps_url}
                      target="_blank"
                      rel="noreferrer"
                      className="neu-btn-soft inline-flex items-center justify-center gap-1.5 rounded-xl px-3.5 py-2 text-xs font-semibold text-foreground transition"
                    >
                      <Navigation className="size-3.5 text-primary" />
                      Directions
                      <ExternalLink className="size-3 opacity-60" />
                    </a>
                    <button
                      type="button"
                      onClick={() => setSelectedDoctor(doc)}
                      className="neu-btn-primary inline-flex items-center justify-center rounded-xl px-3.5 py-2 text-xs font-semibold transition"
                    >
                      Consult / Share Report
                    </button>
                  </div>
                </div>
              )
            })
          )}
        </div>

        {/* Live Map & Coordinates Card */}
        <div className="glass-panel flex flex-col gap-4 rounded-3xl p-5">
          <div className="flex items-center justify-between gap-2">
            <div className="min-w-0">
              <h3 className="font-display truncate text-base font-semibold text-foreground">
                {focusedDoctor ? focusedDoctor.name : 'Live GPS Map'}
              </h3>
              <p className="font-mono text-xs text-muted-foreground">
                Lat {mapLat.toFixed(4)} · Lon {mapLon.toFixed(4)}
              </p>
            </div>
            <span className="size-2.5 shrink-0 rounded-full bg-success" />
          </div>
          <div className="neu-inset h-[380px] w-full overflow-hidden rounded-2xl p-1">
            <iframe title="Live location map" src={mapUrl} className="h-full w-full rounded-xl border-0" loading="lazy" />
          </div>
          <p className="text-xs leading-relaxed text-muted-foreground">
            Click any clinic card to center the map on its exact coordinates, or export your PDF report from the 3D
            Analysis tab to share with your neurologist.
          </p>
        </div>
      </div>

      {selectedDoctor ? (
        <div
          className="fixed inset-0 z-50 flex items-center justify-center bg-foreground/35 p-4 backdrop-blur-sm"
          onClick={() => setSelectedDoctor(null)}
        >
          <div
            className="glass-panel w-full max-w-md space-y-4 rounded-3xl p-6"
            onClick={(e) => e.stopPropagation()}
          >
            <h3 className="font-display text-xl font-semibold text-foreground">Connect with {selectedDoctor.name}</h3>
            <p className="text-sm text-muted-foreground">
              {selectedDoctor.doctor_name} ·{' '}
              <span className="font-mono font-semibold text-primary">{selectedDoctor.distance_km} km away</span>
            </p>
            <div className="glass-card space-y-2 rounded-2xl p-4 text-xs text-muted-foreground">
              <p>
                <strong className="text-foreground">Specialty:</strong> {selectedDoctor.specialty}
              </p>
              <p>
                <strong className="text-foreground">Address:</strong> {selectedDoctor.address}
              </p>
              <p>
                <strong className="text-foreground">Phone:</strong>{' '}
                <span className="font-mono text-primary">{selectedDoctor.phone}</span>
              </p>
              {selectedDoctor.opening_hours ? (
                <p>
                  <strong className="text-foreground">Hours:</strong> {selectedDoctor.opening_hours}
                </p>
              ) : null}
              {prediction ? (
                <p>
                  <strong className="text-foreground">Screening Note Ready:</strong> {prediction.probPdPct}% PD
                  likelihood ({prediction.saliencySummary?.peak_region ?? 'Midbrain focus'})
                </p>
              ) : null}
            </div>
            <div className="flex justify-end gap-2.5 pt-2">
              <button
                type="button"
                onClick={() => setSelectedDoctor(null)}
                className="neu-btn-soft rounded-xl px-4 py-2 text-xs font-semibold text-foreground"
              >
                Close
              </button>
              <a
                href={selectedDoctor.maps_url}
                target="_blank"
                rel="noreferrer"
                className="neu-btn-primary rounded-xl px-4 py-2 text-xs font-semibold"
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
