import { memo } from 'react'

// Tyre compounds as the sidewall colours the broadcast uses, so the letter is readable at a glance.
export const COMPOUND = {
  SOFT: { k: 'S', c: '#e8423a' },
  MEDIUM: { k: 'M', c: '#f2c230' },
  HARD: { k: 'H', c: '#e9e7e2' },
  INTERMEDIATE: { k: 'I', c: '#3fae5a' },
  WET: { k: 'W', c: '#2f7fd8' },
}

const winText = (p) => (p == null ? '—' : p < 0.001 ? '<0.1' : p > 0.999 && p < 1 ? '>99.9' : (p * 100).toFixed(1))
const deltaText = (d) => `${d >= 0 ? '+' : '−'}${Math.abs(d * 100).toFixed(1)}`
// + still behind the car ahead, − in front of it
const sec = (v) => (v == null ? '—' : `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(1)}s`)
// The next-lap outlook behind a tower arrow, in one sentence. Forecast, not a promise.
const trendTitle = (r) => {
  const g = r.gapOutlook
  const who = g?.aheadCode || 'the car ahead'
  const verb = r.gapTrend === 'closing' ? 'closing on' : 'losing ground to'
  if (!g) return `Next lap: ${verb} ${who}`
  const range = g.low != null && g.high != null ? ` (likely ${sec(g.low)} to ${sec(g.high)}; − means in front)` : ''
  return `Next-lap forecast: ${verb} ${who}, gap ${sec(g.now)} → ${sec(g.value)}${range}`
}

/**
 * The whole field in one list: running order and the model's win chance side by side.
 *
 * It replaces two things that used to sit apart - a top-five running order beside the track and a
 * timing tower further down - because the question a viewer brings to both is the same one: where
 * is this car, and what does the model think of it. The win figure is a bar as well as a number so
 * the list reads as a distribution, not twenty separate claims.
 *
 * Rows are plain data assembled by the page; nothing here fetches or derives probabilities.
 *   { driverId, code, team, colour, position, gapToLeader, compound, tyreLife, pitted,
 *     winProbability, winDelta, out }
 */
function FieldTower({ rows, selectedId, onSelect, moverId, lap, note, label = 'Running order' }) {
  if (!rows?.length) return <div className="empty">Waiting for the field…</div>
  const max = Math.max(...rows.map((r) => r.winProbability ?? 0), 0.01)
  return (
    <div className="tower">
      <div className="tower-head" aria-hidden="true">
        <span>{label}</span><span>Tyre</span><span className="r">Gap</span>
        <span className="r">{lap ? 'Win' : 'Win'}</span><span className="r">Δ lap</span>
      </div>
      <ol className="tower-list" aria-label={label}>
        {rows.map((r) => {
          const tyre = COMPOUND[r.compound]
          const d = r.winDelta
          const on = r.driverId === selectedId
          return (
            <li key={r.driverId || r.code}>
              <button type="button"
                className={`tower-row${on ? ' on' : ''}${moverId && r.driverId === moverId ? ' mover' : ''}${r.out ? ' out' : ''}`}
                aria-pressed={on}
                aria-label={`P${r.position ?? '—'} ${r.code}, win ${winText(r.winProbability)}%`}
                onClick={() => onSelect?.(r.driverId)}>
                <span className="tw-pos">{r.position ?? '—'}</span>
                <span className="tw-team" style={{ background: r.colour || '#888' }} />
                <span className="tw-code">{r.code}</span>
                <span className="tw-tyre" title={r.compound ? `${r.compound.toLowerCase()}${r.tyreLife == null ? '' : ` · ${Math.round(r.tyreLife)} laps`}` : 'Tyre unknown'}>
                  {tyre && <i style={{ '--c': tyre.c }}>{tyre.k}</i>}
                  {r.tyreLife == null ? '' : Math.round(r.tyreLife)}
                  {r.pitted && <em>PIT</em>}
                </span>
                <span className="tw-gap">
                  {r.gapTrend && (
                    <i className={`tw-trend ${r.gapTrend}`}
                      title={trendTitle(r)}
                      aria-label={trendTitle(r)}>{r.gapTrend === 'closing' ? '▲' : '▼'}</i>
                  )}
                  {r.position === 1 ? '—' : r.gapToLeader == null ? '' : `+${Number(r.gapToLeader).toFixed(1)}`}
                </span>
                <span className="tw-win">
                  <span className="tw-winbar" style={{ width: `${((r.winProbability ?? 0) / max) * 100}%`, background: r.colour || '#888' }} />
                  <span className="tw-winnum">{winText(r.winProbability)}</span>
                </span>
                <span className={`tw-delta ${d > 0.0005 ? 'up' : d < -0.0005 ? 'down' : ''}`}>
                  {d == null || Math.abs(d) < 0.0005 ? '·' : deltaText(d)}
                </span>
              </button>
            </li>
          )
        })}
      </ol>
      {note && <p className="tower-note">{note}</p>}
    </div>
  )
}

export default memo(FieldTower)
