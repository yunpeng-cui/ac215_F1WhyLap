// Colour theme: dark (the design's own) or light. Kept in this browser only, like the other
// preferences, and applied as `data-theme` on <html>, which is what the light palette in
// styles.css is keyed on.
import { useCallback, useEffect, useState } from 'react'

export const THEMES = ['dark', 'light']
const KEY = 'whylap-theme'
// The browser's own chrome (address bar on a phone) follows the page background
const CHROME = { dark: '#0c0d0f', light: '#f5f4ef' }

// The saved theme, or dark: anything else in storage, or storage being blocked, means the default
export function readTheme() {
  try {
    return localStorage.getItem(KEY) === 'light' ? 'light' : 'dark'
  } catch {
    return 'dark'
  }
}

export const otherTheme = (theme) => (theme === 'light' ? 'dark' : 'light')

// Put the theme on the page. Called once before React renders (main.jsx), so a saved light theme
// does not flash dark first, and again on every change.
export function applyTheme(theme) {
  document.documentElement.dataset.theme = theme
  document.querySelector('meta[name="theme-color"]')?.setAttribute('content', CHROME[theme] || CHROME.dark)
}

export function saveTheme(theme) {
  try {
    localStorage.setItem(KEY, theme)
  } catch {
    // Private mode or blocked storage: the theme simply does not persist.
  }
}

// Hook returning [theme, setTheme]; setting applies and saves
export function useTheme() {
  const [theme, setThemeState] = useState(readTheme)
  useEffect(() => {
    applyTheme(theme)
    saveTheme(theme)
  }, [theme])
  const setTheme = useCallback((next) => setThemeState(THEMES.includes(next) ? next : 'dark'), [])
  return [theme, setTheme]
}
