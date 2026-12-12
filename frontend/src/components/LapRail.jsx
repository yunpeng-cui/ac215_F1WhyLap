import { memo, useRef } from 'react'

/**
 * One tick per lap of the race. Laps already run are solid and can be selected to look back at;
 * laps still to come are an outline and cannot. The diamond marks a lap where the model moved by
 * ten points or more for some car.
 *
 * Looking back is not a scrubber: it never moves the race clock, and it can only reach laps the
 * replay has already revealed, so nothing about the rest of the race is fetched or shown.
 *
 * With a pointer the rail is read by position: pressing anywhere on it, or dragging along it,
 * picks the lap under the pointer, clamped to the laps already run. A tick is a few pixels wide
 * at 70 laps, too narrow to aim at, and on a phone too narrow to tap. The buttons stay for the
 * keyboard and for screen readers.
 */
function LapRail({ total, lap, viewLap, moments, onPick }) {
  const dragging = useRef(false)
  if (!total) return null
  const marked = new Map((moments || []).map((m) => [m.lap, m]))
  const pickAt = (event) => {
    const box = event.currentTarget.getBoundingClientRect()
    if (!box.width || !lap) return
    const at = Math.min(lap, Math.max(1, Math.ceil(((event.clientX - box.left) / box.width) * total)))
    onPick?.(at === lap ? null : at)
  }
  return (
    <div className="lap-rail" role="group" aria-label={`Laps: ${lap} of ${total} run`}
      onPointerDown={(event) => {
        if (event.button !== 0) return
        dragging.current = true
        event.currentTarget.setPointerCapture?.(event.pointerId)
        pickAt(event)
      }}
      onPointerMove={(event) => { if (dragging.current) pickAt(event) }}
      onPointerUp={() => { dragging.current = false }}
      onPointerCancel={() => { dragging.current = false }}>
      {Array.from({ length: total }, (_, i) => i + 1).map((l) => {
        const m = marked.get(l)
        const future = l > lap
        const cls = future ? 'future' : l === viewLap && viewLap !== lap ? 'view' : l === lap ? 'now' : 'past'
        return (
          <button key={l} type="button" disabled={future}
            className={`lap-tick ${cls}${m ? ' moment' : ''}`}
            // A pointer press is handled by the rail above; detail 0 is Enter or Space
            onClick={(event) => { if (event.detail === 0) onPick?.(l === lap ? null : l) }}
            title={future ? `Lap ${l} · not run yet` : m ? `Lap ${l} · ${m.code} ${m.delta >= 0 ? '+' : '−'}${Math.abs(m.delta * 100).toFixed(1)} pts` : `Lap ${l}`}
            aria-label={future ? `Lap ${l}, not run yet` : `Look at lap ${l}`} />
        )
      })}
    </div>
  )
}

export default memo(LapRail)

/** The lap with the biggest single move, for each lap where that move is at least `threshold`. */
export function keyMoments(laps, model, threshold = 0.1) {
  const out = []
  const value = (d) => (model ? d.winProbabilityBy?.[model] ?? d.winProbability : d.winProbability)
  for (let i = 1; i < laps.length; i += 1) {
    const before = new Map(laps[i - 1].drivers.map((d) => [d.driverId, value(d)]))
    let best = null
    laps[i].drivers.forEach((d) => {
      const now = value(d)
      const was = before.get(d.driverId)
      if (now == null || was == null) return
      const delta = now - was
      if (!best || Math.abs(delta) > Math.abs(best.delta)) best = { lap: laps[i].lap, code: d.code, driverId: d.driverId, delta }
    })
    if (best && Math.abs(best.delta) >= threshold) out.push(best)
  }
  return out
}
