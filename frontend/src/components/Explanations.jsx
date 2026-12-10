import { modelColour } from './ProbabilityChart.jsx'
import { modelName } from './ModelSwitch.jsx'
import { useMlFamiliarity } from '../data/mlFamiliarity.js'
import { Info } from './ui.jsx'

/**
 * Why the selected model moved one car's win chance at one lap.
 *
 * Read in three steps, most plain first: a headline that says what happened to the number, the
 * model's own main reason under it, then a waterfall from last lap's value through each
 * contribution to this lap's - so the parts can be seen to add up to the headline.
 *
 * Everything shown is the server's rendered explanation. The headline and the waterfall's two ends
 * are read out of the first plain sentence ("Sainz: 72.7% → 47.7% chance to win (−25.0 pts).")
 * rather than recomputed, so they cannot disagree with it; if that sentence ever changes shape the
 * panel falls back to printing it verbatim and drawing the signed bars instead of a running total.
 * Nothing here ranks, rewrites or summarises the reasons: an explanation the page edited would no
 * longer be an explanation of the model.
 */
export default function Explanations({ explanations, models, active, driverCode, lap, note, raceLap, onBack, colour, loading, fallback }) {
  const [familiarity] = useMlFamiliarity()
  const familiar = familiarity === 'familiar'
  const candidates = models?.length ? models : Object.keys(explanations || {})
  // The selected model when it has an explanation; otherwise whichever model does (six 2024 races
  // have LightGBM packs only), named in the panel so it is clear whose reasons these are.
  const selected = explanations?.[active] ? active : candidates.find((id) => explanations?.[id])
  const looking = raceLap != null && lap != null && lap !== raceLap

  const kicker = (
    <div className="why-kicker">
      <span>Why{lap ? ` · lap ${lap}` : ''}{selected ? ` · ${modelName(selected)}` : ''}</span>
      {looking && onBack && <button type="button" className="why-back" onClick={onBack}>Back to lap {raceLap}</button>}
    </div>
  )

  if (!selected) {
    if (loading) {
      return (
        <div className="why single-col">
          <div>{kicker}<div className="empty"><span className="spinner" aria-hidden="true" />Reading the model’s reasons…</div></div>
        </div>
      )
    }
    // No published reasons for this car and lap. Rather than an empty panel, say what the timing
    // shows changed - labelled as exactly that, so it is never mistaken for the model's account.
    // `note` is what the server said about the missing pack, for the advanced view.
    if (fallback) {
      const change = fallback.before != null && fallback.now != null ? fallback.now - fallback.before : null
      return (
        <section className="why single-col explain-card" aria-label={`What changed for ${fallback.name} at lap ${lap}`}>
          <div className="why-text">
            {kicker}
            <h2 className="why-headline" style={{ '--team': colour }}>
              <span className="why-bar" aria-hidden="true" />
              {change == null
                ? `${fallback.name} is on ${(fallback.now * 100).toFixed(1)}%`
                : headline(fallback.name, { before: fallback.before, now: fallback.now, change })}
              {change != null && Math.abs(change) >= 0.0005 && (
                <span className={`why-d ${change >= 0 ? 'up' : 'down'}`}>{points(change)} pts</span>
              )}
            </h2>
            <p className="why-deck">The model’s own reasons aren’t published for this lap. What the timing shows changed:</p>
            {fallback.facts.length > 0
              ? <ul className="explain-plain">{fallback.facts.map((line) => <li key={line}>{line}</li>)}</ul>
              : <p className="small muted" style={{ paddingLeft: 14 }}>Nothing in the timing changed for this car since the lap before.</p>}
            {familiar && note && <p className="small muted track-caption" style={{ paddingLeft: 14 }}>{note}</p>}
          </div>
        </section>
      )
    }
    return (
      <div className="why single-col">
        <div>{kicker}<div className="empty">{(familiar && note) || 'No explanation for this lap.'}</div></div>
      </div>
    )
  }

  const body = explanations[selected] || {}
  const plain = body.plain || []
  const lines = body.lines || []
  const parsed = parseChange(plain[0])
  const name = parsed?.name && parsed.name.length > 3 ? parsed.name : driverCode || parsed?.name
  const reasons = parsed ? plain.slice(1) : plain
  const deck = reasons[0]
  const rest = reasons.slice(1)

  // Where every model with a pack puts this car now, read from each one's own first sentence.
  const readings = candidates
    .map((id) => ({ id, value: parseChange(explanations?.[id]?.plain?.[0])?.now }))
    .filter((r) => r.value != null)
  const spread = readings.length > 1 ? Math.max(...readings.map((r) => r.value)) - Math.min(...readings.map((r) => r.value)) : 0

  return (
    <section className="why explain-card on" aria-label={`Why ${driverCode || 'this car'} moved at lap ${lap}`}>
      <div className="why-text">
        {kicker}
        {familiar && selected !== active && active && (
          <p className="small muted">No explanation from {modelName(active)} for this race; showing {modelName(selected)}.</p>
        )}
        <h2 className="why-headline" style={{ '--team': colour }}>
          <span className="why-bar" aria-hidden="true" />
          {parsed ? headline(name, parsed) : plain[0] || `${driverCode || 'This car'} at lap ${lap}`}
          {parsed?.change != null && Math.abs(parsed.change) >= 0.0005 && (
            <span className={`why-d ${parsed.change >= 0 ? 'up' : 'down'}`}>{points(parsed.change)} pts</span>
          )}
          {!familiar && <> <Info>How much each factor moved the win chance since the last lap.</Info></>}
        </h2>
        {deck && <p className="why-deck">{deck}</p>}
        {rest.length > 0 && <ul className="explain-plain">{rest.map((line, i) => <li key={i}>{line}</li>)}</ul>}
        {!plain.length && !lines.length && <p className="small muted">This model produced no sentence for this lap.</p>}
        {readings.length > 1 && (
          <p className="why-models" aria-label="Where each model puts this car">
            {readings.map((r) => (
              <span key={r.id} className={r.id === selected ? 'on' : ''}>
                <span className="model-dot" style={{ background: modelColour(r.id), display: 'inline-block', marginRight: 5 }} aria-hidden="true" />
                {modelName(r.id)} <b>{(r.value * 100).toFixed(1)}%</b>
              </span>
            ))}
            {spread >= 0.15 && <span className="spread">{Math.round(spread * 100)} pts apart — the backtest could not separate these models</span>}
          </p>
        )}
        {/* The technical account is the same pack read term by term. A viewer new to machine
            learning gets the plain version only; it is never a different explanation. */}
        {lines.length > 0 && (familiar || !plain.length) && (
          <details className="explain-technical" open={!plain.length}>
            <summary>Technical detail</summary>
            <ul>{lines.map((line, i) => <li key={i}>{line}</li>)}</ul>
          </details>
        )}
        {familiar && (
          <p className="small muted track-caption" style={{ paddingLeft: 14 }}>
            Built from SHAP values of the selected model&apos;s own score — coefficients for the conditional logit,
            shape functions for the EBM, TreeSHAP for LightGBM — grouped into factors. The split between this
            driver and the rest of the field is an exact Shapley value, and the parts add back up to the change shown.
          </p>
        )}
      </div>
      {parsed?.before != null
        ? <Waterfall bars={body.bars || body.factors || []} before={parsed.before} now={parsed.now} driver={driverCode} />
        : <FactorBars bars={body.bars || body.factors} driver={driverCode} />}
    </section>
  )
}

const points = (p) => `${p >= 0 ? '+' : '−'}${Math.abs(p * 100).toFixed(1)}`

function headline(name, { before, now, change }) {
  if (before == null) return `${name} is on ${(now * 100).toFixed(1)}%`
  if (Math.abs(change) < 0.0005) return `${name} holds at ${(now * 100).toFixed(1)}%`
  return `${name}’s chance ${change > 0 ? 'rises' : 'falls'} from ${(before * 100).toFixed(1)}% to ${(now * 100).toFixed(1)}%`
}

/**
 * "Sainz: 72.7% → 47.7% chance to win (−25.0 pts)." -> { name, before, now, change }.
 * Also accepts a sentence without the arrow ("Sainz: 29.4% chance to win.") as a level with no
 * change. Anything else returns null and the caller shows the sentence as it is.
 */
export function parseChange(sentence) {
  if (!sentence) return null
  const moved = /^(.+?):\s*([\d.]+)%\s*→\s*([\d.]+)%/.exec(sentence)
  if (moved) {
    const before = Number(moved[2]) / 100
    const now = Number(moved[3]) / 100
    if (!Number.isFinite(before) || !Number.isFinite(now)) return null
    return { name: moved[1].trim(), before, now, change: now - before }
  }
  const level = /^(.+?):\s*([\d.]+)%\s*chance/.exec(sentence)
  if (level) return { name: level[1].trim(), before: null, now: Number(level[2]) / 100, change: null }
  return null
}

/**
 * Last lap's probability, then each contribution, then this lap's, as a running total. The largest
 * five contributions get a row each; the rest are folded into one "smaller factors" row rather than
 * dropped, so the steps always land on this lap's value.
 */
function Waterfall({ bars, before, now }) {
  const all = bars || []
  const items = all.filter((b) => Math.abs(b.points) >= 0.002).sort((a, b) => Math.abs(b.points) - Math.abs(a.points)).slice(0, 5)
  // Close the walk on the published number, not on the sum of the bars: the sentence rounds to a
  // tenth of a point and the bars do not, so the residual row absorbs the difference either way.
  const rest = (now - before) - items.reduce((sum, b) => sum + b.points, 0)
  if (Math.abs(rest) >= 0.0005) items.push({ factor: 'rest', label: 'smaller factors', points: rest })
  if (!items.length) return null
  let acc = before
  const steps = items.map((b) => { const from = acc; acc += b.points; return { ...b, from, to: acc } })
  const lo = Math.min(before, now, ...steps.map((s) => Math.min(s.from, s.to)))
  const hi = Math.max(before, now, ...steps.map((s) => Math.max(s.from, s.to)))
  const pad = (hi - lo) * 0.06 || 0.02
  const sx = (v) => Math.max(0, Math.min(100, ((v - (lo - pad)) / (hi - lo + pad * 2)) * 100))
  return (
    <div className="wf" role="list" aria-label="From last lap's win chance to this lap's, contribution by contribution">
      <div className="wf-row total" role="listitem">
        <span>Lap before</span>
        <span className="wf-track"><i style={{ left: 0, width: `${sx(before)}%` }} /></span>
        <b>{(before * 100).toFixed(1)}%</b>
      </div>
      {steps.map((s, i) => (
        <div key={s.factor} className={`wf-row ${s.points >= 0 ? 'up' : 'down'}${s.kind === 'field' ? ' field' : ''}`} role="listitem">
          <span title={s.label}>{s.label}{s.kind && <small>{s.kind === 'field' ? 'other cars' : 'own'}</small>}</span>
          <span className="wf-track">
            <i style={{ left: `${sx(Math.min(s.from, s.to))}%`, width: `${Math.max(0.5, Math.abs(sx(s.to) - sx(s.from)))}%` }} />
            {i < steps.length - 1 && <em style={{ left: `${sx(s.to)}%` }} aria-hidden="true" />}
          </span>
          <b>{points(s.points)}</b>
        </div>
      ))}
      <div className="wf-row total now" role="listitem">
        <span>This lap</span>
        <span className="wf-track"><i style={{ left: 0, width: `${sx(now)}%` }} /></span>
        <b>{(now * 100).toFixed(1)}%</b>
      </div>
    </div>
  )
}

/**
 * The signed-bar fallback: what moved the win chance, in percentage points, in two groups - the
 * driver's own situation and the other cars - with the total underneath.
 */
function FactorBars({ bars, driver }) {
  const all = bars || []
  if (!all.length) return null
  const scale = Math.max(...all.map((row) => Math.abs(row.points)), 1e-9)
  const total = all.reduce((sum, row) => sum + row.points, 0)
  const groups = [
    [driver ? `${driver}'s own situation` : 'Own situation', all.filter((row) => row.kind !== 'field')],
    ['Other cars', all.filter((row) => row.kind === 'field')],
  ]
  const hasField = groups[1][1].length > 0
  return (
    <div className="factor-bars" role="list" aria-label="What moved the win chance, in percentage points">
      {groups.map(([title, rows]) => {
        const shown = rows.filter((row) => Math.abs(row.points) >= 0.0005)
        if (!shown.length) return null
        return (
          <div key={title} className="factor-group">
            {hasField && <div className="factor-group-title small muted">{title}</div>}
            {shown.map((row) => (
              <div className={`factor-row${row.kind === 'field' ? ' from-field' : ''}`} role="listitem" key={row.factor}>
                <span className="factor-label">{row.label}</span>
                <span className="factor-track" aria-hidden="true">
                  <span className={`factor-bar ${row.points >= 0 ? 'up' : 'down'}`} style={{ width: `${(50 * Math.abs(row.points)) / scale}%` }} />
                </span>
                <span className={`factor-value ${row.points >= 0 ? 'up' : 'down'}`}>{points(row.points)} pts</span>
              </div>
            ))}
          </div>
        )
      })}
      {hasField && (
        <div className="factor-row factor-total">
          <span className="factor-label">Total change</span>
          <span />
          <span className={`factor-value ${total >= 0 ? 'up' : 'down'}`}>{points(total)} pts</span>
        </div>
      )}
    </div>
  )
}
