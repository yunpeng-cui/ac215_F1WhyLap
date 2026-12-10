// Small shared UI pieces used by every page
import { useAdvanced } from '../data/mlFamiliarity.js'

// Team colors; unknown teams get a stable color from a hash of the name
const TEAM_COLORS = {
  Ferrari: '#e80020', McLaren: '#ff8700', Mercedes: '#27f4d2', 'Red Bull Racing': '#3671c6',
  'Aston Martin': '#229971', Alpine: '#ff87bc', Williams: '#64c4ff', RB: '#6692ff',
  'Haas F1 Team': '#b6babd', Sauber: '#52e252', Renault: '#fff500', 'Racing Point': '#f596c8',
  // The same teams under the names later feeds use for them.
  'Red Bull': '#3671c6', 'RB F1 Team': '#6692ff', 'Racing Bulls': '#6692ff', 'Alpine F1 Team': '#ff87bc',
  'Kick Sauber': '#52e252', Haas: '#b6babd',
}

/**
 * A probability as a percentage, reporting a bound rather than rounding through 0% or 100%.
 *
 * At one decimal place 0.99998 formats as "100.0%" and 0.00001 as "0.0%". Neither is what the
 * model said, and both read as claims it is not entitled to make: that a car still running
 * cannot win, or that another has already won. Measured on São Paulo 2024, lap 69 - the EBM had
 * Verstappen at 0.99998 and Ocon at 0.000004, and the page showed 100.0% and 0.0%.
 *
 * The two ends are treated differently, because in this pipeline they are produced differently.
 * An exact 1.0 is real: ADR-005's normalisation deliberately caps a car there, and it has to be
 * shown as 100.0% or a column of podium figures stops visibly adding to three. An exact 0.0 is
 * not real - it is a softmax underflowing, `exp(a very negative number)` reaching the bottom of
 * a float. The same São Paulo snapshot has the conditional logit and the EBM at exactly 0.0 for
 * Colapinto and Hulkenberg while LightGBM has them at 0.0006, and all three cars were circling
 * the track. No model earned the right to say a running car cannot win, so a zero is reported
 * as a bound like any other number too small to print.
 */
export const pct = (value, digits = 1) => {
  if (value == null) return 'Unavailable'
  const smallest = 10 ** -digits
  const shown = (value * 100).toFixed(digits)
  if (Number(shown) >= 100 && value < 1) return `>${(100 - smallest).toFixed(digits)}%`
  if (Number(shown) <= 0) return `<${smallest.toFixed(digits)}%`
  return `${shown}%`
}
export const position = (value) => (value == null ? '—' : Number(value).toFixed(1))

export function teamColor(team = '') {
  if (TEAM_COLORS[team]) return TEAM_COLORS[team]
  let hash = 0
  for (const character of team) hash = (hash * 31 + character.charCodeAt(0)) >>> 0
  return `hsl(${hash % 360} 58% 44%)`
}

// A small "i" that shows a note on hover or keyboard focus. For second-level detail that is worth
// keeping within reach but not worth a line on the page.
export function Info({ children, align = 'left' }) {
  return (
    <span className={`info${align === 'right' ? ' right' : ''}`} tabIndex={0}>
      <span className="info-mark" aria-hidden="true">i</span>
      <span className="info-tip" role="tooltip">{children}</span>
    </span>
  )
}

// The page-level switch between the plain view and the one with the technical detail. One setting
// for the whole app, remembered in this browser.
export function AdvancedToggle() {
  const [advanced, setAdvanced] = useAdvanced()
  return (
    <label className="advanced-toggle">
      <input type="checkbox" role="switch" checked={advanced} onChange={(event) => setAdvanced(event.target.checked)} />
      <span className="switch" aria-hidden="true" />
      Show advanced view
    </label>
  )
}

// Titled box with an optional hover note beside the title and an optional element on the right
export function Card({ title, info, right, children, className = '' }) {
  return (
    <section className={`card ${className}`}>
      {(title || right) && <div className="card-head">{title && <h3>{title}{info && <Info>{info}</Info>}</h3>}{right}</div>}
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
