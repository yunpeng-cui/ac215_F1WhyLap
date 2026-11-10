import { modelColour } from './ProbabilityChart.jsx'
import { modelName } from './ModelSwitch.jsx'
import { useMlFamiliarity } from '../data/mlFamiliarity.js'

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
  const selected = candidates.includes(active) ? active : candidates.find((id) => explanations?.[id])
  const ids = selected && explanations?.[selected] ? [selected] : []
  if (!ids.length) {
    // `note` is what the server said, passed down by the caller. The sentence this replaced named
    // a cause instead - that the lap was the session's first and so had nothing to have moved
    // from. That is a real reason, and it was almost never this one: most races here have no
    // explanation pack published at all, so it was wrong on every lap of all of them. A plausible
    // wrong reason costs more than no reason, because it stops the reader looking.
    return <div className="empty">{note || 'No explanation was returned for this lap.'}</div>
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
              <h4 style={{ '--model': modelColour(id) }}>
                <span className="model-dot" style={{ background: modelColour(id) }} aria-hidden="true" />
                {modelName(id)}
              </h4>
              {plain.length ? (
                <ul className="explain-plain">{plain.map((line, i) => <li key={i}>{line}</li>)}</ul>
              ) : !lines.length && <p className="small muted">This model produced no sentence for this lap.</p>}
              <FactorBars factors={body.factors} />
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
      <p className="small muted track-caption">
        {driverCode ? <><b>{driverCode}</b>, at lap <b>{lap}</b>. </> : null}
        {familiar
          ? <>Built from SHAP values of the selected model's own score — coefficients for the conditional logit,
            shape functions for the EBM, TreeSHAP for LightGBM — grouped into factors. The split between this
            driver and the rest of the field is an exact Shapley value; inside the driver's part, points are
            shared in proportion to each input's SHAP value, and the parts add back up to the change shown.</>
          : <>These reasons come from the selected model itself: each bar is how much one part of the race
            situation pushed the win probability up or down since the last lap, and the bars add up to this
            driver's part of the change. They describe what the model reacted to, not what caused anything
            on track.</>}
      </p>
    </>
  )
}

/** The driver's SHAP factors as signed horizontal bars, in percentage points. */
function FactorBars({ factors }) {
  const rows = (factors || []).filter((row) => Math.abs(row.points) >= 0.0005)
  if (!rows.length) return null
  const scale = Math.max(...rows.map((row) => Math.abs(row.points)))
  return (
    <div className="factor-bars" role="list" aria-label="What moved the win probability, in percentage points">
      {rows.map((row) => (
        <div className="factor-row" role="listitem" key={row.factor}>
          <span className="factor-label">{row.label}</span>
          <span className="factor-track" aria-hidden="true">
            <span
              className={`factor-bar ${row.points >= 0 ? 'up' : 'down'}`}
              style={{ width: `${(50 * Math.abs(row.points)) / scale}%` }}
            />
          </span>
          <span className={`factor-value ${row.points >= 0 ? 'up' : 'down'}`}>
            {row.points >= 0 ? '+' : '−'}{Math.abs(row.points * 100).toFixed(1)} pts
          </span>
        </div>
      ))}
    </div>
  )
}
