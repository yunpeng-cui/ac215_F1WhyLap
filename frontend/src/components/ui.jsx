// Small shared UI pieces used by every page

// Team colors; unknown teams get a stable color from a hash of the name
const TEAM_COLORS = {
  Ferrari: '#e80020', McLaren: '#ff8700', Mercedes: '#27f4d2', 'Red Bull Racing': '#3671c6',
  'Aston Martin': '#229971', Alpine: '#ff87bc', Williams: '#64c4ff', RB: '#6692ff',
  'Haas F1 Team': '#b6babd', Sauber: '#52e252', Renault: '#fff500', 'Racing Point': '#f596c8',
}

// pct(0.123) -> "12.3%", position(4.26) -> "4.3"; missing values get a placeholder
export const pct = (value, digits = 1) => (value == null ? 'Unavailable' : `${(value * 100).toFixed(digits)}%`)
export const position = (value) => (value == null ? '—' : Number(value).toFixed(1))

export function teamColor(team = '') {
  if (TEAM_COLORS[team]) return TEAM_COLORS[team]
  let hash = 0
  for (const character of team) hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  return `hsl(${hash % 360} 58% 44%)`
}

// Titled box with an optional element on the right (pill, toggle)
export function Card({ title, right, children, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && <div className="card-head">{title && <h3>{title}</h3>}{right}</div>}
      {children}
    </section>
  )
}

// Driver code with a team-color bar
export function DriverTag({ code, team, full = false }) {
  return (
    <span className="driver-tag">
      <span className="team-bar" style={{ background: teamColor(team) }} />
      <b>{code || '—'}</b>
      {full && team && <span className="muted small">{team}</span>}
    </span>
  )
}

// Horizontal bar for a value between 0 and max (clamped)
export function Bar({ value, color = 'var(--accent)', max = 1 }) {
  const width = value == null ? 0 : Math.max(0, Math.min(1, value / max)) * 100
  return <div className="bar"><div className="bar-fill" style={{ width: `${width}%`, background: color }} /></div>
}

// Big number with a label and an optional note
export function Stat({ label, value, note }) {
  return <div className="stat"><div className="stat-label">{label}</div><div className="stat-value">{value}</div>{note && <div className="small muted">{note}</div>}</div>
}

// Info / warning / error box
export function Notice({ children, kind = '' }) {
  return <div className={`notice ${kind}`}>{children}</div>
}

// Spinner + label
export function Loading({ label = 'Loading…' }) {
  return <div className="empty"><span className="spinner" aria-hidden="true" />{label}</div>
}
