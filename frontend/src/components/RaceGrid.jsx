import { useEffect, useMemo, useRef, useState } from 'react'
import { pct } from './ui.jsx'
import { COMPOUND } from './FieldTower.jsx'

const LABEL = 132
const VALUE = 96
const ROW = 22

/**
 * The race so far as one grid: cars down, laps across.
 *
 * Shading is the selected model's win probability, the notch is a pit stop (a car's `stops` going
 * up between two laps), and the laps still to run are a compressed strip with nothing in it -
 * the page only ever holds the laps it has played, so there is nothing to draw there.
 *
 * `laps` is [{ lap, drivers: [{ driverId, code, team, position, stops, compound, tyreLife,
 * winProbability, winProbabilityBy }] }] in lap order.
 */
export default function RaceGrid({ laps, total, model, selectedId, viewLap, colours, onPick }) {
  const ref = useRef(null)
  const [width, setWidth] = useState(0)
  const [hover, setHover] = useState(null)
  useEffect(() => {
    if (!ref.current) return undefined
    const ro = new ResizeObserver(([entry]) => setWidth(Math.round(entry.contentRect.width)))
    ro.observe(ref.current)
    return () => ro.disconnect()
  }, [laps.length > 0]) // eslint-disable-line react-hooks/exhaustive-deps -- the measured node only exists once there are laps

  const value = (d) => (d ? (model ? d.winProbabilityBy?.[model] ?? d.winProbability : d.winProbability) : null)
  const lap = laps.at(-1)?.lap || 0
  const first = laps[0]?.lap || 1
  const byLap = useMemo(() => new Map(laps.map((l) => [l.lap, new Map(l.drivers.map((d) => [d.driverId, d]))])), [laps])

  // Current order, then cars that have dropped out, in the order they were last seen.
  const rows = useMemo(() => {
    const latest = (laps.at(-1)?.drivers || []).slice().sort((a, b) => (a.position ?? 99) - (b.position ?? 99))
    const seen = new Set(latest.map((d) => d.driverId))
    const gone = []
    for (let i = laps.length - 2; i >= 0; i -= 1) {
      laps[i].drivers.forEach((d) => {
        if (!seen.has(d.driverId)) { seen.add(d.driverId); gone.push({ ...d, out: laps[i].lap }) }
      })
    }
    return [...latest, ...gone]
  }, [laps])

  if (!laps.length) return <div className="empty">The grid fills in as laps are played.</div>

  const span = Math.max(lap - first + 1, 1)
  const gridW = Math.max(0, width - LABEL - VALUE)
  const futureW = total > lap ? Math.min(gridW * 0.16, (total - lap) * 4) : 0
  const cw = (gridW - futureW - 8) / span
  const fw = total > lap ? futureW / (total - lap) : 0
  const x = (l) => (l <= lap ? LABEL + (l - first) * cw : LABEL + span * cw + 8 + (l - lap - 1) * fw)
  const H = rows.length * ROW
  const hp = hover ? value(byLap.get(hover.lap)?.get(hover.id)) : null
  const hb = hover ? value(byLap.get(hover.lap - 1)?.get(hover.id)) : null
  const ticks = [1, 5, 10, 15, 20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70].filter((l) => l >= first && l < lap - 1)

  return (
    <div className="race-grid" ref={ref} onMouseLeave={() => setHover(null)}>
      <div className="rg-legend">
        <span>0</span><i className="rg-ramp" /><span>100%</span>
        <span className="rg-pitkey"><em />pit stop</span>
        <span>Select a cell to read that driver at that lap.</span>
        {hover && (
          <b className="rg-hover">
            {hover.code} · L{hover.lap} · {pct(hp)}{hp != null && hb != null ? ` · ${hp - hb >= 0 ? '+' : '−'}${Math.abs((hp - hb) * 100).toFixed(1)} pts` : ''}
          </b>
        )}
      </div>
      {width > 0 && (
        <svg width={width} height={H + 22} role="grid" aria-label={`Win probability by driver and lap, laps ${first} to ${lap}`}>
          <g transform="translate(0,18)">
            {ticks.map((l) => <text key={l} x={x(l) + cw / 2} y={-6} textAnchor="middle" className="rg-axis">{l}</text>)}
            <text x={x(lap) + cw / 2} y={-6} textAnchor="middle" className="rg-now">L{lap}</text>
            {total > lap && <text x={x(lap + 1)} y={-6} className="rg-axis">→ {total}</text>}
            {Array.from({ length: Math.max(0, total - lap) }, (_, k) => lap + 1 + k).map((l) => (
              <line key={l} x1={x(l) + fw / 2} x2={x(l) + fw / 2} y1={2} y2={H - 2} className="rg-future" />
            ))}
            {rows.map((r, i) => {
              const y = i * ROW
              const on = r.driverId === selectedId
              const now = value(r)
              const prev = value(laps.at(-2) && byLap.get(laps.at(-2).lap)?.get(r.driverId))
              const d = !r.out && now != null && prev != null ? now - prev : null
              const tyre = COMPOUND[r.compound]
              const lastLap = r.out || lap
              return (
                <g key={r.driverId} className={`rg-row${on ? ' on' : ''}${r.out ? ' out' : ''}`}>
                  {on && <rect x={0} y={y} width={width} height={ROW} className="rg-rowbg" />}
                  <text x={18} y={y + 15} textAnchor="end" className="rg-pos">{r.out ? '—' : r.position}</text>
                  <rect x={26} y={y + 5} width={3} height={ROW - 10} style={{ fill: colours?.get(r.code) || '#888' }} />
                  <text x={36} y={y + 15} className="rg-code">{r.code}</text>
                  <text x={LABEL - 10} y={y + 15} textAnchor="end" className="rg-tyre">
                    {r.out ? `out L${r.out + 1}` : `${tyre?.k || ''}${r.tyreLife == null ? '' : Math.round(r.tyreLife)}`}
                  </text>
                  {laps.filter((l) => l.lap <= lastLap).map((l, k) => {
                    const row = byLap.get(l.lap)?.get(r.driverId)
                    const p = value(row)
                    if (p == null) return null
                    const before = k > 0 ? byLap.get(laps[k - 1].lap)?.get(r.driverId) : null
                    const pit = before && row.stops != null && before.stops != null && row.stops > before.stops
                    return (
                      <g key={l.lap} role="gridcell" aria-label={`${r.code} lap ${l.lap}, ${pct(p)}`}
                        onMouseEnter={() => setHover({ id: r.driverId, code: r.code, lap: l.lap })}
                        onClick={() => onPick?.(r.driverId, l.lap)}>
                        <rect x={x(l.lap) + 0.5} y={y + 2} width={Math.max(cw - 1, 1)} height={ROW - 4} className="rg-cell"
                          style={{ fillOpacity: p < 0.0005 ? 0.05 : 0.12 + Math.sqrt(p) * 0.88 }} />
                        {pit && <path d={`M${x(l.lap)},${y + 2}l${Math.min(cw, 7)},0l${-Math.min(cw, 7)},${Math.min(cw, 7)}z`} className="rg-pit" />}
                      </g>
                    )
                  })}
                  {!r.out && (
                    <>
                      <text x={width - VALUE + 8} y={y + 15} className="rg-val">{now == null ? '—' : now < 0.001 ? '<0.1' : (now * 100).toFixed(1)}</text>
                      <text x={width - 4} y={y + 15} textAnchor="end" className={`rg-dv ${d > 0.0005 ? 'up' : d < -0.0005 ? 'down' : ''}`}>
                        {d == null || Math.abs(d) < 0.0005 ? '·' : `${d >= 0 ? '+' : '−'}${Math.abs(d * 100).toFixed(1)}`}
                      </text>
                    </>
                  )}
                </g>
              )
            })}
            <rect x={x(lap)} y={0} width={cw} height={H} className="rg-nowcol" />
            {(() => {
              const i = rows.findIndex((r) => r.driverId === selectedId)
              const at = viewLap || lap
              return i < 0 || at < first ? null : <rect x={x(at)} y={i * ROW + 1} width={cw} height={ROW - 2} className="rg-pick" />
            })()}
          </g>
        </svg>
      )}
    </div>
  )
}
