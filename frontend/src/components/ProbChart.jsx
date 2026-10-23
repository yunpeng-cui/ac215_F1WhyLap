import { useState } from 'react'
import { DRIVER_MAP } from '../data/mock.js'

// LEGACY (first wireframe): no current page imports this. Kept for reference.
// Win probability over laps for a set of drivers.
// Shades safety car and rain laps so viewers can link jumps to events.
export default function ProbChart({ laps, codes, currentLap, metric = 'win', onPickLap, height = 260, highlight }) {
  const [hover, setHover] = useState(null)
  const W = 720
  const H = height
  const pad = { l: 40, r: 56, t: 12, b: 26 }
  const N = laps.length - 1
  // Scales: lap -> x pixel, probability 0..1 -> y pixel (SVG y grows downward)
  const x = (l) => pad.l + (l / N) * (W - pad.l - pad.r)
  const y = (v) => pad.t + (1 - v) * (H - pad.t - pad.b)
  const shown = laps.slice(0, currentLap + 1)

  // Safety Car and rain laps become shaded background bands
  const bands = []
  laps.forEach((s) => {
    if (s.lap === 0) return
    if (s.track === 'SC') bands.push({ lap: s.lap, kind: 'sc' })
    else if (s.rain) bands.push({ lap: s.lap, kind: 'rain' })
  })

  // Mouse x position -> nearest lap, for the hover tooltip
  const handleMove = (e) => {
    const r = e.currentTarget.getBoundingClientRect()
    const px = ((e.clientX - r.left) / r.width) * W
    const l = Math.round(((px - pad.l) / (W - pad.l - pad.r)) * N)
    setHover(Math.max(0, Math.min(N, l)))
  }

  // Layers: event bands, grid, lap labels, one line per driver, current lap cursor, hover line + tooltip
  return (
    <div className="chart-wrap">
      <svg
        viewBox={`0 0 ${W} ${H}`}
        className="chart"
        onMouseMove={handleMove}
        onMouseLeave={() => setHover(null)}
        onClick={() => hover != null && onPickLap && onPickLap(hover)}
        role="img"
        aria-label="Win probability by lap"
      >
        {bands.map((b) => (
          <rect key={b.lap} x={x(b.lap - 0.5)} width={x(1) - x(0)} y={pad.t} height={H - pad.t - pad.b} className={`band-${b.kind}`} />
        ))}
        {[0, 0.25, 0.5, 0.75, 1].map((t) => (
          <g key={t}>
            <line x1={pad.l} x2={W - pad.r} y1={y(t)} y2={y(t)} className="grid" />
            <text x={pad.l - 6} y={y(t) + 4} className="axis" textAnchor="end">
              {t * 100}%
            </text>
          </g>
        ))}
        {[0, Math.round(N / 4), Math.round(N / 2), Math.round((3 * N) / 4), N].map((l) => (
          <text key={l} x={x(l)} y={H - 8} className="axis" textAnchor="middle">
            {l === 0 ? 'Start' : `L${l}`}
          </text>
        ))}
        {codes.map((c) => {
          const d = DRIVER_MAP[c]
          const pts = shown.map((s) => `${x(s.lap)},${y(s.probs[c]?.[metric] ?? 0)}`).join(' ')
          const last = shown[shown.length - 1].probs[c]?.[metric] ?? 0
          const dim = highlight && highlight !== c
          return (
            <g key={c} opacity={dim ? 0.3 : 1}>
              <polyline points={pts} fill="none" stroke={d.color} strokeWidth={highlight === c ? 3 : 2} strokeLinejoin="round" />
              <circle cx={x(currentLap)} cy={y(last)} r="3.5" fill={d.color} />
              <text x={x(currentLap) + 6} y={y(last) + 4} className="line-label" fill={d.color}>
                {c}
              </text>
            </g>
          )
        })}
        <line x1={x(currentLap)} x2={x(currentLap)} y1={pad.t} y2={H - pad.b} className="cursor" />
        {hover != null && <line x1={x(hover)} x2={x(hover)} y1={pad.t} y2={H - pad.b} className="hover-line" />}
      </svg>
      {hover != null && (
        <div className="chart-tip">
          <b>{hover === 0 ? 'Pre race' : `Lap ${hover}`}</b>
          {hover > currentLap ? (
            <div className="muted small">Not revealed</div>
          ) : (
            codes.map((c) => (
              <div key={c} className="small">
                <span style={{ color: DRIVER_MAP[c].color }}>■</span> {c} {((laps[hover].probs[c]?.[metric] ?? 0) * 100).toFixed(0)}%
              </div>
            ))
          )}
        </div>
      )}
      <div className="legend small muted">
        <span><i className="sw sw-sc" /> Safety Car</span>
        <span><i className="sw sw-rain" /> Rain</span>
      </div>
    </div>
  )
}
