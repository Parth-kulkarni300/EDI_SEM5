'use client'

import { Moon, Sun } from 'lucide-react'
import { useEffect, useState } from 'react'

export type ThemeMode = 'light' | 'dark'

const STORAGE_KEY = 'neurolens-theme'
const THEME_EVENT = 'neurolens-theme-change'

function applyThemeToDom(mode: ThemeMode) {
  const root = document.documentElement
  if (mode === 'dark') {
    root.classList.add('dark')
  } else {
    root.classList.remove('dark')
  }
}

export function useThemeMode() {
  const [theme, setTheme] = useState<ThemeMode>('light')

  useEffect(() => {
    const sync = () => {
      const saved = localStorage.getItem(STORAGE_KEY)
      const isDark = saved === 'dark' || (!saved && document.documentElement.classList.contains('dark'))
      setTheme(isDark ? 'dark' : 'light')
    }
    sync()
    window.addEventListener(THEME_EVENT, sync)
    return () => window.removeEventListener(THEME_EVENT, sync)
  }, [])

  function updateTheme(next: ThemeMode) {
    localStorage.setItem(STORAGE_KEY, next)
    applyThemeToDom(next)
    setTheme(next)
    window.dispatchEvent(new Event(THEME_EVENT))
  }

  return {
    theme,
    setTheme: updateTheme,
    toggleTheme: () => updateTheme(theme === 'dark' ? 'light' : 'dark'),
  }
}

export function ThemeToggle({ compact = true }: { compact?: boolean }) {
  const { theme, toggleTheme } = useThemeMode()
  const isDark = theme === 'dark'

  return (
    <button
      type="button"
      onClick={toggleTheme}
      aria-label={isDark ? 'Switch to light parchment mode' : 'Switch to dark evergreen mode'}
      title={isDark ? 'Switch to Light Mode' : 'Switch to Dark Mode'}
      className="neu-btn-soft inline-flex h-9 items-center gap-2 rounded-xl px-3 text-xs font-semibold text-primary transition"
    >
      {isDark ? <Sun className="size-4" aria-hidden /> : <Moon className="size-4" aria-hidden />}
      {!compact ? <span>{isDark ? 'Light Mode' : 'Dark Mode'}</span> : null}
    </button>
  )
}
