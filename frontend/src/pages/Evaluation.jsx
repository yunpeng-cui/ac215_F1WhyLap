import { BRIER_BY_LAP, CALIBRATION, EVAL_METRICS, TRUST_METRICS } from '../data/mock.js'
import { Card } from '../components/ui.jsx'

function Calibration() {
  const S = 240, p = 30
  const x = (v) => p + v * (S - 2 * p)
  const y = (v) => S - p - v * (S - 2 * p)
  return (
    <svg viewBox={`0 0 ${S} ${S}`} className="chart square">
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="diag" />
      <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(0)} className="grid" />
      <line x1={x(0)} y1={y(0)} x2={x(0)} y2={y(1)} className="grid" />
      <polyline points={CALIBRATION.map(([a, b]) => `${x(a)},${y(b)}`).join(' ')} fill="none" stroke="var(--accent)" strokeWidth="2" />
      {CALIBRATION.map(([a, b]) => (
        <circle key={a} cx={x(a)} cy={y(b)} r="3.5" fill="var(--accent)" />
      ))}
      <text x={S / 2} y={S - 6} className="axis" textAnchor="middle">Predicted</text>
      <text x={10} y={S / 2} className="axis" textAnchor="middle" transform={`rotate(-90 10 ${S / 2})`}>Observed</text>
    </svg>
  )
}

function BrierByLap() {
  const W = 720, H = 250, p = { l: 44, r: 12, t: 12, b: 30 }
  const max = 0.06
  const x = (v) => p.l + (v / 100) * (W - p.l - p.r)
  const y = (v) => p.t + (1 - v / max) * (H - p.t - p.b)
  const line = (k) => BRIER_BY_LAP.map((d) => `${x(d.pct)},${y(d[k])}`).join(' ')
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="chart">
      {[0, 0.02, 0.04, 0.06].map((t) => (
        <g key={t}>
          <line x1={p.l} x2={W - p.r} y1={y(t)} y2={y(t)} className="grid" />
          <text x={p.l - 6} y={y(t) + 4} className="axis" textAnchor="end">{t.toFixed(2)}</text>
        </g>
      ))}
      {[0, 25, 50, 75, 100].map((t) => (
        <text key={t} x={x(t)} y={H - 10} className="axis" textAnchor="middle">{t}%</text>
      ))}
      <polyline points={line('grid')} fill="none" stroke="var(--ink-3)" strokeWidth="2" strokeDasharray="5 4" />
      <polyline points={line('ours')} fill="none" stroke="var(--accent)" strokeWidth="2.5" />
    </svg>
  )
}

export default function Evaluation() {
  return (
    <div className="stack">
      <div className="page-head">
        <h1>Evaluation</h1>
      </div>

      <div className="grid-2">
        <Card title="Prediction quality">
          <table className="table">
            <thead>
              <tr>
                <th>Metric</th>
                <th>Model</th>
                <th>Baseline</th>
              </tr>
            </thead>
            <tbody>
              {EVAL_METRICS.map((m) => {
                const better = m.lowerBetter ? m.ours < m.grid : m.ours > m.grid
                return (
                  <tr key={m.metric}>
                    <td>{m.metric}</td>
                    <td className={better ? 'pos-t' : 'neg-t'}>
                      <b>{m.ours}</b>
                    </td>
                    <td className="muted">{m.grid}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </Card>
        <Card title="Brier score by race progress">
          <BrierByLap />
          <div className="legend small muted">
            <span><i className="sw" style={{ background: 'var(--accent)' }} /> Model</span>
            <span><i className="sw dashed" /> Baseline</span>
          </div>
        </Card>
      </div>

      <div className="grid-3">
        <Card title="Calibration">
          <Calibration />
        </Card>
        <Card title="Explanation trust">
          <div className="trust">
            {TRUST_METRICS.slice(0, 3).map((t) => (
              <div key={t.name} className="trust-row">
                <div className="trust-val">{t.value}</div>
                <b>{t.name}</b>
              </div>
            ))}
          </div>
        </Card>
        <Card title="Fan understanding">
          <div className="trust-row">
            <div className="trust-val">{TRUST_METRICS[3].value}</div>
            <b>Quiz score gain</b>
          </div>
        </Card>
      </div>
    </div>
  )
}
