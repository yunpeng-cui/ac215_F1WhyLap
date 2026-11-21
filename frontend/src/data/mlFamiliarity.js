// How familiar the viewer is with machine learning, kept in this browser only.
//
// 'new' (the default) hides model family names behind plain complexity labels and drops the
// method notes written for people who know what a conditional logit is; 'familiar' shows
// everything as before. A module-level store rather than React state, so that the plain
// `modelName(id)` helper used across pages can read it without every caller becoming a hook.
import { useSyncExternalStore } from 'react'

const KEY = 'whylap-ml-familiarity'
export const LEVELS = ['new', 'familiar']
const listeners = new Set()

function read() {
  try {
    const saved = localStorage.getItem(KEY)
    return LEVELS.includes(saved) ? saved : 'new'
  } catch {
    return 'new'
  }
}

let current = read()

export const mlFamiliarity = () => current
export const isFamiliar = () => current === 'familiar'

export function setMlFamiliarity(level) {
  if (!LEVELS.includes(level) || level === current) return
  current = level
  try {
    localStorage.setItem(KEY, level)
  } catch {
    // Private mode or blocked storage: the choice lasts until the tab closes.
  }
  listeners.forEach((listener) => listener())
}

function subscribe(listener) {
  listeners.add(listener)
  return () => listeners.delete(listener)
}

// Hook for components that must re-render when the setting changes: [level, setLevel]
export function useMlFamiliarity() {
  return [useSyncExternalStore(subscribe, mlFamiliarity), setMlFamiliarity]
}

// "Show advanced view" is this same setting under the name the pages use: on shows model family
// names, method notes and pipeline detail; off (the default) keeps a page to what a viewer needs.
export function useAdvanced() {
  const [level, setLevel] = useMlFamiliarity()
  return [level === 'familiar', (on) => setLevel(on ? 'familiar' : 'new')]
}

// Plain labels by how much machinery each model has, simplest first. The in-race candidates are
// ordered by what they can represent: one weight per input (conditional logit), one curve per
// input (EBM), then interacting trees (LightGBM). The logistic baselines sit below all three.
const PLAIN = {
  original: 'Simple',
  expanded: 'Complex',
  logreg: 'Basic',
  condlogit: 'Simple',
  ebm: 'Complex',
  lightgbm: 'More complex',
}

// 'inrace-lightgbm-f0f1-v0.4' -> 'lightgbm'; short ids pass through
export function modelFamily(id) {
  const match = /^inrace-([a-z]+)-/.exec(id || '')
  return match ? match[1] : id
}

export const plainModelName = (id) => PLAIN[modelFamily(id)]

// The models that have an explanation pack for this race, from the race catalog. Older API
// responses without the list leave every model in.
export function explainable(modelIds, race) {
  const have = race?.capabilities?.explainedModels
  return Array.isArray(have) ? modelIds.filter((id) => have.includes(modelFamily(id))) : modelIds
}
