// How a session's time is written on screen. Both of these live here rather than in a page
// because the home page and the live page show the same calendar and must word it the same way:
// two copies drifted apart would have the same session counting down differently in two places.

export function countdown(seconds) {
  if (seconds == null) return ''
  const s = Math.max(0, seconds)
  const d = Math.floor(s / 86400)
  const h = Math.floor((s % 86400) / 3600)
  const m = Math.floor((s % 3600) / 60)
  if (d) return `${d}d ${h}h`
  if (h) return `${h}h ${String(m).padStart(2, '0')}m`
  return `${m}m`
}

export function localTime(iso) {
  if (!iso) return '—'
  return new Date(iso).toLocaleString(undefined, {
    weekday: 'short', month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit',
  })
}

// Official 2026 calendar snapshot. This remains explicit static UI content so
// it cannot be mistaken for a live schedule feed or an upcoming-race forecast.
export const UPCOMING_RACES = [
  { round: 18, code: 'USA', name: 'United States Grand Prix', city: 'Austin', country: 'United States', dates: 'OCT 23–25', theme: 'austin' },
  { round: 19, code: 'MEX', name: 'Mexico City Grand Prix', city: 'Mexico City', country: 'Mexico', dates: 'OCT 30–NOV 1', theme: 'mexico' },
  { round: 20, code: 'BRA', name: 'São Paulo Grand Prix', city: 'São Paulo', country: 'Brazil', dates: 'NOV 6–8', theme: 'brazil' },
  { round: 21, code: 'LV', name: 'Las Vegas Grand Prix', city: 'Las Vegas', country: 'United States', dates: 'NOV 19–21', theme: 'vegas' },
  { round: 22, code: 'QAT', name: 'Qatar Grand Prix', city: 'Lusail', country: 'Qatar', dates: 'NOV 27–29', theme: 'qatar' },
  { round: 23, code: 'UAE', name: 'Abu Dhabi Grand Prix', city: 'Abu Dhabi', country: 'United Arab Emirates', dates: 'DEC 4–6', theme: 'abudhabi' },
]
