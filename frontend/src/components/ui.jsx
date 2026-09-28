import { DRIVER_MAP } from '../data/mock.js'

export const pct = (v, d = 0) => (v == null ? '·' : `${(v * 100).toFixed(d)}%`)

export function Card({ title, right, children, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && (
        <div className="card-head">
          {title && <h3>{title}</h3>}
          {right}
        </div>
      )}
      {children}
    </section>
  )
}

export function DriverTag({ code, full = false }) {
  const d = DRIVER_MAP[code]
  if (!d) return null
  return (
    <span className="driver-tag">
      <span className="team-bar" style={{ background: d.color }} />
      <b>{code}</b>
      {full && <span className="muted small"> {d.name}</span>}
    </span>
  )
}

const TYRE = { SOFT: ['S', '#e10600'], MEDIUM: ['M', '#f5c400'], HARD: ['H', '#d9d9d9'], INTER: ['I', '#39b54a'], WET: ['W', '#2f7de1'] }
export function Tyre({ compound, age }) {
  const [l, c] = TYRE[compound] || ['?', '#999']
  return (
    <span className="tyre" title={`${compound}${age != null ? `, ${age} laps old` : ''}`}>
      <span className="tyre-dot" style={{ borderColor: c }}>{l}</span>
      {age != null && <span className="small muted">{age}</span>}
    </span>
  )
}

export function Bar({ value, color = 'var(--accent)', max = 1 }) {
  return (
    <div className="bar">
      <div className="bar-fill" style={{ width: `${Math.max(0, Math.min(1, value / max)) * 100}%`, background: color }} />
    </div>
  )
}

export function Stat({ label, value }) {
  return (
    <div className="stat">
      <div className="stat-label">{label}</div>
      <div className="stat-value">{value}</div>
    </div>
  )
}

// horizontal +/- bars for "why did this change"
export function Attribution({ factors, unit = 'pp' }) {
  if (!factors || !factors.length) return <div className="muted small">No change</div>
  const max = Math.max(...factors.map((f) => Math.abs(f.value)), 0.001)
  return (
    <div className="attr">
      {factors.map((f) => (
        <div className="attr-row" key={f.name}>
          <div className="attr-name">{f.name}</div>
          <div className="attr-track">
            <div className="attr-mid" />
            <div
              className={`attr-fill ${f.value >= 0 ? 'pos' : 'neg'}`}
              style={{
                width: `${(Math.abs(f.value) / max) * 50}%`,
                left: f.value >= 0 ? '50%' : `${50 - (Math.abs(f.value) / max) * 50}%`,
              }}
            />
          </div>
          <div className={`attr-val ${f.value >= 0 ? 'pos-t' : 'neg-t'}`}>
            {f.value >= 0 ? '+' : ''}
            {(f.value * 100).toFixed(1)} {unit}
          </div>
        </div>
      ))}
    </div>
  )
}
