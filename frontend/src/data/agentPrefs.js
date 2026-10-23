// Race Agent preferences, kept in this browser only (shared by the Agent page and Settings).
import { useEffect, useState } from 'react'

// Defaults: show the working flow and send race context
const DEFAULTS = { showFlow: true, useContext: true }
const KEY = 'whylap-agent-prefs'

// Saved prefs merged over the defaults; bad JSON or blocked storage falls back to defaults
function read() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || '{}') }
  } catch {
    return { ...DEFAULTS }
  }
}

// Hook returning [prefs, update]; update({ showFlow: false }) merges and saves automatically
export function useAgentPrefs() {
  const [prefs, setPrefs] = useState(read)
  useEffect(() => {
    try {
      localStorage.setItem(KEY, JSON.stringify(prefs))
    } catch {
      // Private mode or blocked storage: preferences simply do not persist.
    }
  }, [prefs])
  const update = (patch) => setPrefs((current) => ({ ...current, ...patch }))
  return [prefs, update]
}
