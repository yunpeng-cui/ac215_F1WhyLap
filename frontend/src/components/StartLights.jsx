import { useCallback, useEffect, useRef, useState } from 'react'

// One light every second, then a hold before they go out. The real hold is deliberately variable
// so nobody can time it; a fixed one here is honest enough for a replay and keeps the wait short.
const LIGHT_MS = 1000
const HOLD_MS = 1200
const MUTE_KEY = 'whylap.startlights.muted'

/**
 * Five lights, then out.
 *
 * The tones are synthesised rather than sampled: a short sine burst per light. That keeps the
 * sound original - no broadcast audio is copied - and means there is no asset to ship, load or
 * fail to load. It is a nod to the real sequence, not a recording of it.
 *
 * Three rules about when it may run, all of which exist because an effect that fires on its own
 * is worse than no effect:
 *
 *   Only on a real start. Not on page load, not when the model changes, not when the viewer
 *   moves through the race. Finishing loading is not the race starting.
 *   Only after a click. Browsers will not play audio before a gesture, and more to the point,
 *   nobody asked for a noise.
 *   Only once per race.
 */
export default function StartLights({ run, onDone }) {
  const [lit, setLit] = useState(0)
  const [out, setOut] = useState(false)
  const [muted, setMuted] = useState(() => {
    try { return localStorage.getItem(MUTE_KEY) === '1' } catch { return false }
  })
  const audio = useRef(null)
  const timers = useRef([])

  const toggleMute = useCallback(() => {
    setMuted((current) => {
      const next = !current
      try { localStorage.setItem(MUTE_KEY, next ? '1' : '0') } catch { /* private window */ }
      return next
    })
  }, [])

  const beep = useCallback((frequency = 760, seconds = 0.3) => {
    if (muted) return
    try {
      audio.current = audio.current || new (window.AudioContext || window.webkitAudioContext)()
      const context = audio.current
      // Created inside a click handler's call stack, so the context is allowed to start.
      if (context.state === 'suspended') context.resume()
      const osc = context.createOscillator()
      const gain = context.createGain()
      osc.type = 'sine'
      osc.frequency.value = frequency
      // A short envelope rather than a raw on/off: a square edge on a gain node clicks audibly.
      const now = context.currentTime
      gain.gain.setValueAtTime(0.0001, now)
      gain.gain.exponentialRampToValueAtTime(0.22, now + 0.015)
      gain.gain.exponentialRampToValueAtTime(0.0001, now + seconds)
      osc.connect(gain).connect(context.destination)
      osc.start(now)
      osc.stop(now + seconds + 0.02)
    } catch {
      // No audio is not a reason to skip the lights.
    }
  }, [muted])

  // The sequence is a six-second timeline, and it must survive the page re-rendering underneath
  // it. Depending on `beep` and `onDone` directly meant every parent render tore the timers down
  // and started the count again from zero: the lights sat flickering between one and two and
  // never went out. That was invisible while the caller started the race on the click - the
  // lights were decoration running beside a race that had already begun - and became a page that
  // never starts the moment the race began waiting for them. Read through refs, so the effect
  // depends on `run` alone and the latest callbacks are still the ones that fire.
  const latest = useRef({ beep, onDone })
  latest.current = { beep, onDone }

  useEffect(() => {
    if (!run) return undefined
    const ping = (...args) => latest.current.beep(...args)
    setLit(0)
    setOut(false)
    const reduced = window.matchMedia?.('(prefers-reduced-motion: reduce)')?.matches
    const step = reduced ? 250 : LIGHT_MS
    for (let i = 1; i <= 5; i += 1) {
      timers.current.push(setTimeout(() => { setLit(i); ping() }, step * i))
    }
    // Lights out gets its own tone - lower and longer than the five. The five count down to a
    // moment that was silent, so the one instant the sequence exists to mark was the only one a
    // viewer could not hear. `onDone` fires here too, and the caller starts the race on it, so
    // the sound, the lights and the clock are the same event rather than three near ones.
    timers.current.push(setTimeout(() => {
      setOut(true)
      ping(380, 0.75)
      latest.current.onDone?.()
    }, step * 5 + (reduced ? 300 : HOLD_MS)))
    const list = timers.current
    return () => { list.forEach(clearTimeout); timers.current = [] }
  }, [run])

  if (!run) return null

  return (
    <div className={`start-lights${out ? ' out' : ''}`} role="status" aria-live="polite">
      <div className="gantry" aria-hidden="true">
        {[1, 2, 3, 4, 5].map((column) => (
          <div key={column} className={`light-col${!out && lit >= column ? ' on' : ''}`}>
            <span /><span />
          </div>
        ))}
      </div>
      <p className="small">{out ? 'Lights out — away we go.' : `Lights ${lit} of 5.`}</p>
      <button className="btn ghost small" onClick={toggleMute} aria-pressed={muted}>
        {muted ? 'Sound off' : 'Sound on'}
      </button>
    </div>
  )
}
