import { modelColour } from './ProbabilityChart.jsx'
import { isFamiliar, plainModelName, useMlFamiliarity } from '../data/mlFamiliarity.js'

// The three the backtest shortlisted and could not separate. The long names are here rather than
// in the payload because they are presentation, and the payload carries ids.
export const MODEL_NAMES = {
  condlogit: 'Conditional logit',
  lightgbm: 'LightGBM',
  ebm: 'EBM',
  logreg: 'Logistic regression',
  // Short forms of the replay's artifact ids. The full names carry their feature set and
  // backtest period, which belong in the model picker at the top of the page, not on a chip
  // beside a chart where only "which line is which" is being asked.
  'inrace-condlogit-f0f1-v0.4': 'Conditional logit',
  'inrace-lightgbm-f0f1-v0.4': 'LightGBM',
  'inrace-ebm-f0f1-v0.4': 'EBM',
  'inrace-logreg-f0f1-v0.4': 'Logistic F0+F1',
  'inrace-logreg-v0.2': 'Logistic v0.2',
}

// Viewers who chose "new to ML" in Settings see a complexity label instead of the family name.
// `fallback` is the server's own name for an id this table does not know.
export const modelName = (id, fallback) =>
  (!isFamiliar() && plainModelName(id)) || MODEL_NAMES[id] || fallback || id

/**
 * Which model is highlighted - not which one is running.
 *
 * All of them run on every tick and all of them are drawn; this only moves the emphasis. That
 * distinction is the whole point of showing three: the evaluation could not separate them, so
 * hiding two and calling the third "the model" would claim a result the backtest did not get.
 */
export default function ModelSwitch({ models, active, onSelect, disabled }) {
  useMlFamiliarity() // re-render the labels when the setting changes
  if (!models?.length) return null
  return (
    <div className="seg small model-switch" role="group" aria-label="Highlight a model">
      {models.map((id) => (
        <button
          key={id}
          className={active === id ? 'on' : ''}
          disabled={disabled}
          onClick={() => onSelect?.(id)}
          title={disabled ? 'Only one model produces this number' : `Highlight ${modelName(id)}`}
        >
          <span className="model-dot" style={{ background: modelColour(id) }} aria-hidden="true" />
          {modelName(id)}
        </button>
      ))}
    </div>
  )
}
