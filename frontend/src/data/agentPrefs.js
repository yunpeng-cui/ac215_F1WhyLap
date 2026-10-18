// Race Agent preferences, kept in this browser only (shared by the Agent page and Settings).
import { useEffect, useState } from 'react'

const DEFAULTS = { showFlow: true, useContext: true }
const KEY = 'whylap-agent-prefs'

function read() {
  try {
    return { ...DEFAULTS, ...JSON.parse(localStorage.getItem(KEY) || '{}') }
  } catch {
    return { ...DEFAULTS }
  }
}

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
