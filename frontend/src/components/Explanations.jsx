import { modelColour } from './ProbabilityChart.jsx'
import { modelName } from './ModelSwitch.jsx'
import { useMlFamiliarity } from '../data/mlFamiliarity.js'
import { Info } from './ui.jsx'

/**
 * What the selected model says about one car at one lap.
 *
 * The probability chart can compare all three models at once. Explanations are intentionally
 * switched one at a time: three long prose columns made the replay page taller than the track and
 * made it unclear which explanation belonged to the highlighted probability.
 *
 * Two readings of the same evidence pack, both rendered by the server and passed through verbatim:
 * `plain`, the SHAP values summed into a few factors a viewer recognises, and `lines`, the
 * technical account. Nothing here rewrites, ranks or summarises them: a rendered explanation that
 * this page then edited would no longer be an explanation of the model.
 */
export default function Explanations({ explanations, models, active, driverCode, lap, note }) {
  const [familiarity] = useMlFamiliarity()
  const familiar = familiarity === 'familiar'
  const candidates = models?.length ? models : Object.keys(explanations || {})
  // The selected model when it has an explanation; otherwise whichever model does (six 2024 races
  // have LightGBM packs only), named in the card so it is clear whose reasons these are.
  const selected = explanations?.[active] ? active : candidates.find((id) => explanations?.[id])
  const ids = selected && explanations?.[selected] ? [selected] : []
  if (!ids.length) {
    // `note` is what the server said, passed down by the caller. The sentence this replaced named
    // a cause instead - that the lap was the session's first and so had nothing to have moved
    // from. That is a real reason, and it was almost never this one: most races here have no
    // explanation pack published at all, so it was wrong on every lap of all of them. A plausible
    // wrong reason costs more than no reason, because it stops the reader looking.
    // The reason is detail for the advanced view; the plain view only needs to know there is none.
    return <div className="empty">{(familiar && note) || 'No explanation for this lap.'}</div>
  }
  return (
    <>
      <div className="explain-grid single">
        {ids.map((id) => {
          const body = explanations[id] || {}
          const lines = body.lines || []
          const plain = body.plain || []
          return (
            <section key={id} className={`explain-card${active === id ? ' on' : ''}`}>
              {familiar && id !== active && active && (
                <p className="small muted">No explanation from {modelName(active)} for this race; showing {modelName(id)}.</p>
              )}
              <h4 style={{ '--model': modelColour(id) }}>
                <span className="model-dot" style={{ background: modelColour(id) }} aria-hidden="true" />
                {modelName(id)}{driverCode ? <span className="explain-driver"> · {driverCode}</span> : null}
                {!familiar && <Info>How much each factor moved the win chance since the last lap.</Info>}
              </h4>
              {plain.length ? (
                <ul className="explain-plain">{plain.map((line, i) => <li key={i}>{line}</li>)}</ul>
              ) : !lines.length && <p className="small muted">This model produced no sentence for this lap.</p>}
              <FactorBars bars={body.bars || body.factors} driver={driverCode} />
              {/* The technical account is the same pack read term by term. A viewer new to machine
                  learning gets the plain version only; it is never a different explanation. */}
              {lines.length > 0 && (familiar || !plain.length) && (
                <details className="explain-technical" open={!plain.length}>
                  <summary className="small muted">Technical detail</summary>
                  <ul>{lines.map((line, i) => <li key={i}>{line}</li>)}</ul>
                </details>
              )}
            </section>
          )
        })}
      </div>
      {/* The method note is for the advanced view; the plain view carries one line on hover. */}
      {familiar && (
        <p className="small muted track-caption">
          {driverCode ? <><b>{driverCode}</b>, at lap <b>{lap}</b>. </> : null}
          Built from SHAP values of the selected model's own score — coefficients for the conditional logit,
          shape functions for the EBM, TreeSHAP for LightGBM — grouped into factors. The split between this
          driver and the rest of the field is an exact Shapley value; inside the driver's part, points are
          shared in proportion to each input's SHAP value, and the parts add back up to the change shown.
        </p>
      )}
    </>
  )
}

const pts = (points) => `${points >= 0 ? '+' : '−'}${Math.abs(points * 100).toFixed(1)} pts`

/**
 * What moved the win chance, as signed bars in percentage points, in two groups: the driver's own
 * situation and the other cars. Together they add up to the change in the first sentence - the
 * total is printed underneath so a viewer can check it.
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
                  <span
                    className={`factor-bar ${row.points >= 0 ? 'up' : 'down'}`}
                    style={{ width: `${(50 * Math.abs(row.points)) / scale}%` }}
                  />
                </span>
                <span className={`factor-value ${row.points >= 0 ? 'up' : 'down'}`}>{pts(row.points)}</span>
              </div>
            ))}
          </div>
        )
      })}
      {hasField && (
        <div className="factor-row factor-total">
          <span className="factor-label">Total change</span>
          <span />
          <span className={`factor-value ${total >= 0 ? 'up' : 'down'}`}>{pts(total)}</span>
        </div>
      )}
    </div>
  )
}
