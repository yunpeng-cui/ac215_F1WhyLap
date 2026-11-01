import { modelColour } from './ProbabilityChart.jsx'
import { modelName } from './ModelSwitch.jsx'

/**
 * What each model says about the same car at the same lap, side by side.
 *
 * Three columns rather than one column that changes with the switch. The models agree about the
 * order far more than about the level, and the interesting thing is usually *where they differ* -
 * which a reader can only see if the three answers are in front of them at once.
 *
 * The sentences are produced by the trainer from the model's own arithmetic and are passed
 * through verbatim. Nothing here rewrites, ranks or summarises them: a rendered explanation that
 * this page then edited would no longer be an explanation of the model.
 */
export default function Explanations({ explanations, models, active, driverCode, lap, note }) {
  const ids = (models?.length ? models : Object.keys(explanations || {})).filter(
    (id) => explanations?.[id],
  )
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
      <div className="explain-grid">
        {ids.map((id) => {
          const lines = explanations[id]?.lines || []
          return (
            <section key={id} className={`explain-card${active === id ? ' on' : ''}`}>
              <h4 style={{ '--model': modelColour(id) }}>
                <span className="model-dot" style={{ background: modelColour(id) }} aria-hidden="true" />
                {modelName(id)}
              </h4>
              {lines.length ? (
                <ul>{lines.map((line, i) => <li key={i}>{line}</li>)}</ul>
              ) : (
                <p className="small muted">This model produced no sentence for this lap.</p>
              )}
            </section>
          )
        })}
      </div>
      <p className="small muted track-caption">
        {driverCode ? <><b>{driverCode}</b>, at lap <b>{lap}</b>. </> : null}
        Each column is built from that model's own arithmetic — coefficients for the conditional
        logit, shape functions for the EBM, TreeSHAP for LightGBM — and the parts are checked to
        add back up to the score the model actually produced. Where the three disagree, they
        disagree here too; none of them is being summarised by the other two.
      </p>
    </>
  )
}
