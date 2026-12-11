'use client'

import {
  createUserWithEmailAndPassword,
  signInWithEmailAndPassword,
  signInWithPopup,
  updateProfile,
} from 'firebase/auth'
import { ArrowLeft, ArrowRight, Lock, Mail, User } from 'lucide-react'
import { type FormEvent, useState } from 'react'
import { getFirebaseAuth, googleProvider, isFirebaseConfigured, saveUserProfile } from '@/lib/firebase'
import type { PatientProfile } from '@/lib/neurolens/types'
import { BrandMark } from './brand-mark'

type AuthViewProps = {
  onSuccess: (profile: PatientProfile) => void
  onBack: () => void
}

function formatFirebaseError(err: unknown): string {
  const msg = err instanceof Error ? err.message : 'Authentication failed.'
  if (msg.includes('auth/invalid-credential') || msg.includes('auth/wrong-password')) {
    return 'Incorrect email or password.'
  }
  if (msg.includes('auth/email-already-in-use')) {
    return 'An account with this email already exists.'
  }
  if (msg.includes('auth/weak-password')) {
    return 'Password should be at least 6 characters.'
  }
  if (msg.includes('auth/invalid-email')) {
    return 'Please enter a valid email address.'
  }
  return msg.replace('Firebase: ', '')
}

export function AuthView({ onSuccess, onBack }: AuthViewProps) {
  const firebaseReady = isFirebaseConfigured()
  const [mode, setMode] = useState<'login' | 'signup'>('login')
  const [name, setName] = useState('')
  const [email, setEmail] = useState('')
  const [password, setPassword] = useState('')
  const [age, setAge] = useState('')
  const [error, setError] = useState('')
  const [isLoading, setIsLoading] = useState(false)

  async function handleSubmit(e: FormEvent) {
    e.preventDefault()
    if (!email.trim() || !password.trim()) {
      setError('Please enter your email and password.')
      return
    }

    const fallbackName =
      name.trim() ||
      email
        .split('@')[0]
        .replace(/[._-]+/g, ' ')
        .replace(/\b\w/g, (c) => c.toUpperCase())

    const auth = getFirebaseAuth()
    if (!auth) {
      // Local fallback when Firebase keys are not yet populated in .env.local
      onSuccess({ name: fallbackName, email: email.trim(), age: age.trim() || undefined })
      return
    }

    setError('')
    setIsLoading(true)
    try {
      if (mode === 'signup') {
        const cred = await createUserWithEmailAndPassword(auth, email.trim(), password)
        if (name.trim()) {
          await updateProfile(cred.user, { displayName: name.trim() })
        }
        await saveUserProfile(cred.user, {
          name: name.trim() || fallbackName,
          age: age.trim() || undefined,
          isNewUser: true,
        })
        onSuccess({
          name: name.trim() || fallbackName,
          email: cred.user.email || email.trim(),
          age: age.trim() || undefined,
        })
      } else {
        const cred = await signInWithEmailAndPassword(auth, email.trim(), password)
        await saveUserProfile(cred.user)
        onSuccess({
          name: cred.user.displayName || fallbackName,
          email: cred.user.email || email.trim(),
        })
      }
    } catch (err) {
      setError(formatFirebaseError(err))
    } finally {
      setIsLoading(false)
    }
  }

  async function handleGoogleLogin() {
    const auth = getFirebaseAuth()
    if (!auth) return
    setError('')
    setIsLoading(true)
    try {
      const cred = await signInWithPopup(auth, googleProvider)
      await saveUserProfile(cred.user)
      onSuccess({
        name: cred.user.displayName || 'Patient',
        email: cred.user.email || '',
      })
    } catch (err) {
      setError(formatFirebaseError(err))
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div className="flex min-h-dvh flex-col items-center justify-center px-4 py-10">
      <div className="w-full max-w-md space-y-5">
        <button
          type="button"
          onClick={onBack}
          className="inline-flex items-center gap-2 text-sm text-slate-400 transition hover:text-slate-100"
        >
          <ArrowLeft className="size-4" />
          Back
        </button>

        <div className="glass-panel rounded-2xl p-7">
          <div className="mb-6 flex items-center gap-3">
            <BrandMark />
            <div>
              <h1 className="text-lg font-semibold text-slate-100">
                {mode === 'login' ? 'Sign in to NeuroLens' : 'Create Patient Account'}
              </h1>
              <p className="text-xs text-slate-400">
                {firebaseReady ? 'Secured with Firebase Authentication' : 'Patient Portal Access'}
              </p>
            </div>
          </div>

          <div className="mb-5 grid grid-cols-2 rounded-lg border border-white/10 bg-black/25 p-1">
            <button
              type="button"
              onClick={() => {
                setMode('login')
                setError('')
              }}
              className={`rounded-md py-1.5 text-sm font-medium transition ${
                mode === 'login' ? 'bg-slate-100 text-slate-950' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Sign in
            </button>
            <button
              type="button"
              onClick={() => {
                setMode('signup')
                setError('')
              }}
              className={`rounded-md py-1.5 text-sm font-medium transition ${
                mode === 'signup' ? 'bg-slate-100 text-slate-950' : 'text-slate-400 hover:text-slate-200'
              }`}
            >
              Create account
            </button>
          </div>

          <form onSubmit={(e) => void handleSubmit(e)} className="space-y-4">
            {mode === 'signup' ? (
              <div className="grid gap-3 sm:grid-cols-3">
                <div className="space-y-1.5 sm:col-span-2">
                  <label htmlFor="auth-name" className="text-xs font-medium text-slate-300">
                    Full Name
                  </label>
                  <div className="relative">
                    <User className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-500" />
                    <input
                      id="auth-name"
                      type="text"
                      value={name}
                      onChange={(e) => setName(e.target.value)}
                      placeholder="Parth Kulkarni"
                      className="glass-input h-10 w-full rounded-lg pl-9 pr-3 text-sm"
                    />
                  </div>
                </div>
                <div className="space-y-1.5">
                  <label htmlFor="auth-age" className="text-xs font-medium text-slate-300">
                    Age
                  </label>
                  <input
                    id="auth-age"
                    type="number"
                    min={1}
                    max={120}
                    value={age}
                    onChange={(e) => setAge(e.target.value)}
                    placeholder="58"
                    className="glass-input h-10 w-full rounded-lg px-3 text-sm"
                  />
                </div>
              </div>
            ) : null}

            <div className="space-y-1.5">
              <label htmlFor="auth-email" className="text-xs font-medium text-slate-300">
                Email
              </label>
              <div className="relative">
                <Mail className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-500" />
                <input
                  id="auth-email"
                  type="email"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                  placeholder="name@example.com"
                  className="glass-input h-10 w-full rounded-lg pl-9 pr-3 text-sm"
                />
              </div>
            </div>

            <div className="space-y-1.5">
              <label htmlFor="auth-password" className="text-xs font-medium text-slate-300">
                Password
              </label>
              <div className="relative">
                <Lock className="pointer-events-none absolute left-3 top-1/2 size-4 -translate-y-1/2 text-slate-500" />
                <input
                  id="auth-password"
                  type="password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                  placeholder="••••••••"
                  className="glass-input h-10 w-full rounded-lg pl-9 pr-3 text-sm"
                />
              </div>
            </div>

            {error ? <p className="text-xs text-rose-400">{error}</p> : null}

            <button
              type="submit"
              disabled={isLoading}
              className="flex h-10 w-full items-center justify-center gap-2 rounded-lg bg-blue-600 text-sm font-semibold text-white transition hover:bg-blue-500 disabled:opacity-50"
            >
              {isLoading ? 'Please wait…' : mode === 'login' ? 'Sign in' : 'Create account'}
              <ArrowRight className="size-4" />
            </button>
          </form>

          {firebaseReady ? (
            <button
              type="button"
              disabled={isLoading}
              onClick={() => void handleGoogleLogin()}
              className="mt-3 flex h-10 w-full items-center justify-center rounded-lg border border-white/12 bg-white/[0.04] text-sm font-medium text-slate-200 transition hover:bg-white/[0.08]"
            >
              Continue with Google
            </button>
          ) : (
            <p className="mt-4 rounded-lg border border-white/10 bg-black/20 p-2.5 text-[11px] leading-relaxed text-slate-400">
              Firebase keys not detected in <code className="font-mono text-slate-300">frontendd/.env.local</code>. Local
              session mode active; add Firebase config keys to enable cloud auth.
            </p>
          )}

          <div className="mt-4 border-t border-white/10 pt-4">
            <button
              type="button"
              onClick={() => onSuccess({ name: 'Guest Patient', email: 'guest@neurolens.local' })}
              className="flex h-9 w-full items-center justify-center rounded-lg text-xs font-medium text-slate-400 transition hover:bg-white/[0.05] hover:text-slate-200"
            >
              Continue as Guest
            </button>
          </div>
        </div>
      </div>
    </div>
  )
}
