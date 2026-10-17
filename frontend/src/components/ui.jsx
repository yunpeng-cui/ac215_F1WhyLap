const TEAM_COLORS = {
  Ferrari: '#e80020', McLaren: '#ff8700', Mercedes: '#27f4d2', 'Red Bull Racing': '#3671c6',
  'Aston Martin': '#229971', Alpine: '#ff87bc', Williams: '#64c4ff', RB: '#6692ff',
  'Haas F1 Team': '#b6babd', Sauber: '#52e252', Renault: '#fff500', 'Racing Point': '#f596c8',
}

export const pct = (value, digits = 1) => (value == null ? 'Unavailable' : `${(value * 100).toFixed(digits)}%`)
export const position = (value) => (value == null ? '—' : Number(value).toFixed(1))

export function teamColor(team = '') {
  if (TEAM_COLORS[team]) return TEAM_COLORS[team]
  let hash = 0
  for (const character of team) hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  return `hsl(${hash % 360} 58% 44%)`
}

export function Card({ title, right, children, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && <div className="card-head">{title && <h3>{title}</h3>}{right}</div>}
      {children}
    </section>
  )
}

export function DriverTag({ code, team, full = false }) {
  return (
    <span className="driver-tag">
      <span className="team-bar" style={{ background: teamColor(team) }} />
      <b>{code || '—'}</b>
      {full && team && <span className="muted small">{team}</span>}
    </span>
  )
}

export function Bar({ value, color = 'var(--accent)', max = 1 }) {
  const width = value == null ? 0 : Math.max(0, Math.min(1, value / max)) * 100
  return <div className="bar"><div className="bar-fill" style={{ width: `${width}%`, background: color }} /></div>
}

export function Stat({ label, value, note }) {
  return <div className="stat"><div className="stat-label">{label}</div><div className="stat-value">{value}</div>{note && <div className="small muted">{note}</div>}</div>
}

export function MetricTab({ active, label, help, onClick }) {
  return (
    <button
      className={active ? 'on' : ''}
      type="button"
      onClick={onClick}
      aria-label={`${label}: ${help}`}
    >
      {label}
      <span className="metric-help" aria-hidden="true">
        ?
        <span className="metric-tooltip" role="tooltip">{help}</span>
      </span>
    </button>
  )
}

export function MetricLabel({ label, help }) {
  return (
    <span className="metric-label">
      {label}
      <span className="metric-help" tabIndex="0" aria-label={help}>
        ?
        <span className="metric-tooltip" role="tooltip">{help}</span>
      </span>
    </span>
  )
}

export function Notice({ children, kind = '' }) {
  return <div className={`notice ${kind}`}>{children}</div>
}

export function Loading({ label = 'Loading…' }) {
  return <div className="empty"><span className="spinner" aria-hidden="true" />{label}</div>
}
