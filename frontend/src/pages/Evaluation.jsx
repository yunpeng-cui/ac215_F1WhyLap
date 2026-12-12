import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../data/api.js'
import { Card, Loading, Notice } from '../components/ui.jsx'
import { useApp } from '../App.jsx'

// [key in metrics.json, label, lower is better?]
const METRICS = [
  ['mae', 'Position MAE', true], ['rmse', 'Position RMSE', true], ['r2', 'R²', false],
  ['winner_pick_accuracy', 'Winner pick accuracy', false], ['podium_overlap', 'Podium overlap', false],
  ['win_brier', 'Win Brier', true], ['podium_brier', 'Podium Brier', true],
  ['winner_log_loss', 'Winner log loss', true], ['win_auc', 'Win AUC', false],
]

// Metric display: 4 decimals, or a percentage
function format(value, percent = false) {
  if (value == null) return 'N/A'
  return percent ? (value * 100).toFixed(1) + '%' : Number(value).toFixed(4)
}

// Calibration plot: predicted vs observed win rate per bin. On the diagonal = well calibrated
function Calibration({ bins = [] }) {
  const size = 260, pad = 32
  const x = (value) => pad + value * (size - pad * 2)
  const y = (value) => size - pad - value * (size - pad * 2)
  return <svg viewBox={'0 0 ' + size + ' ' + size} className="chart square" role="img" aria-label="Calibration plot">
    <line x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} className="diag" />
    {bins.map((bin) => <circle key={bin.bin} cx={x(bin.predicted)} cy={y(bin.observed)} r={Math.max(3, Math.min(7, Math.sqrt(bin.count) / 2))} fill="var(--accent)"><title>{bin.count} samples · predicted {format(bin.predicted, true)} · observed {format(bin.observed, true)}</title></circle>)}
    <text x={size / 2} y={size - 5} textAnchor="middle" className="axis">Predicted</text>
    <text x="10" y={size / 2} textAnchor="middle" className="axis" transform={'rotate(-90 10 ' + size / 2 + ')'}>Observed</text>
  </svg>
}

// In-race table: model vs 'current leader wins' baseline, overall and by race stage
function InRaceEvaluation({ data }) {
  const metrics = data.metrics || {}
  const overall = metrics.all || metrics
  const stages = Object.entries(metrics.by_stage || {})
  const rows = [['Overall', overall], ...stages]
  return <Card title="In-race performance by race stage" right={<span className="pill">Lower Brier is better</span>}>
    <div className="table-scroll"><table className="table"><thead><tr><th>Stage</th><th>Snapshots</th><th>Win Brier<br/><span className="muted">model / leader</span></th><th>Podium Brier<br/><span className="muted">model / top 3</span></th><th>Winner top-pick<br/><span className="muted">model / leader</span></th></tr></thead>
      <tbody>{rows.map(([label, row]) => <tr key={label}>
        <td><b>{label}</b></td><td>{row.rows?.toLocaleString() || 'N/A'}</td>
        <td>{format(row.win_brier?.model)} / {format(row.win_brier?.leader_baseline ?? row.win_brier?.baseline)}</td>
        <td>{format(row.podium_brier?.model)} / {format(row.podium_brier?.top3_baseline ?? row.podium_brier?.baseline)}</td>
        <td>{format(row.winner_top_pick?.model, true)} / {format(row.winner_top_pick?.leader_baseline ?? row.winner_top_pick?.baseline, true)}</td>
      </tr>)}</tbody>
    </table></div>
    {!stages.length && <p className="small muted">Stage breakdown is only present in the held-out test export.</p>}
  </Card>
}

// Developer page: held-out metrics for the pre-race or in-race model, from GET /api/evaluation
export default function Evaluation() {
  const { preRaceModels = [] } = useApp()
  const preRaceDefault = preRaceModels.find((model) => model.default)?.id || 'original'
  const [task, setTask] = useState('preRace')
  const [modelId, setModelId] = useState('')
  const [split, setSplit] = useState('test')
  const [data, setData] = useState(null)
  const [error, setError] = useState('')
  const [inRaceModels, setInRaceModels] = useState([])

  useEffect(() => {
    api.models('inRace').then((rows) => setInRaceModels(rows.filter((row) => row.release && row.available))).catch(() => {})
  }, [])

  // The pre-race default comes from the published artifact, which answers after the page mounts
  useEffect(() => {
    if (task === 'preRace' && !modelId && preRaceModels.length) setModelId(preRaceDefault)
  }, [task, modelId, preRaceModels, preRaceDefault])

  // Reload whenever task, model or split changes
  useEffect(() => {
    setData(null); setError('')
    if (!modelId) return
    const controller = new AbortController()
    api.evaluation(task, modelId, split, { signal: controller.signal })
      .then(setData)
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [task, modelId, split])

  // Changing task resets model and split to that task's defaults
  const switchTask = (next) => {
    setTask(next)
    setModelId(next === 'preRace' ? preRaceDefault : 'inrace-condlogit-f0f1-v0.4')
    setSplit(next === 'preRace' ? 'test' : 'validation')
  }
  // Pre-race baseline: historical grid rates if present, else plain grid order
  const baseline = data?.baselines?.historicalGrid || data?.baselines?.grid

  return <div className="stack">
    <div className="page-head"><div><div className="eyebrow">Developer Center · frozen exports</div><h1>Model Evaluation</h1></div><div className="row gap"><div className="seg"><button className={task === 'preRace' ? 'on' : ''} onClick={() => switchTask('preRace')}>Pre-Race</button><button className={task === 'inRace' ? 'on' : ''} onClick={() => switchTask('inRace')}>In-Race</button></div><Link className="btn" to="/about">Data &amp; pipeline</Link></div></div>
    <div className="control-row">
      <label>Model <select value={modelId} onChange={(event) => setModelId(event.target.value)}>
        {task === 'preRace' ? preRaceModels.map((model) => <option value={model.id} key={model.id}>{model.name}{model.default ? ' · default' : ''}</option>)
          : inRaceModels.map((model) => <option value={model.id} key={model.id}>{model.name}</option>)}
      </select></label>
      <label>Split <select value={split} onChange={(event) => setSplit(event.target.value)}>
        {task === 'inRace' && <option value="validation">2024 expanding-window validation · default</option>}
        <option value="test">Test</option>
        {task === 'preRace' && <option value="validation">Validation</option>}
        {task === 'inRace' && <option value="train">Train · in-sample</option>}
      </select></label>
    </div>
    {error && <Notice kind={task === 'inRace' ? 'warning' : 'error'}>{error}{task === 'inRace' && <> The downloaded branch did not include the exported metrics artifact. Validation is N/A by design for this model.</>}</Notice>}
    {!data && !error && <Loading label="Loading exported evaluation metrics…" />}
    {/* In-sample warning, summary line, then metrics + calibration (pre-race) or stage table (in-race) */}
    {data && <>
      {split === 'train' && <Notice kind="warning"><b>In-sample metrics.</b> Do not use this split to claim generalization.</Notice>}
      <Notice><b>{data.modelVersion}</b> · {data.sampleUnit} · split: <b>{data.split}</b>{data.counts?.rows != null && <> · {data.counts.rows.toLocaleString()} rows{data.counts.races != null && <> across {data.counts.races} races</>}</>}</Notice>
      {task === 'preRace' ? <div className="grid-2">
        <Card title="Prediction quality" right={<span className="pill">Lower is better for error/Brier</span>}><div className="table-scroll"><table className="table"><thead><tr><th>Metric</th><th>{modelId}</th><th>Historical grid baseline</th></tr></thead><tbody>{METRICS.map(([key, label, lower]) => {
          const value = data.metrics[key], comparison = baseline?.[key]
          const percent = key.includes('accuracy') || key.includes('overlap')
          const better = comparison != null && (lower ? value < comparison : value > comparison)
          return <tr key={key}><td>{label}</td><td className={better ? 'pos-t' : ''}><b>{format(value, percent)}</b></td><td>{format(comparison, percent)}</td></tr>
        })}</tbody></table></div></Card>
        <Card title="Win calibration" right={<span className="small muted">Driver-level bins</span>}><Calibration bins={data.metrics.calibration?.win || []} /><p className="small muted">Point size reflects bin count. Calibration is descriptive for the selected split.</p></Card>
      </div> : <>
        <InRaceEvaluation data={data} />
        <ModelConfiguration data={data} />
      </>}
      <Card title="Evaluation protocol"><p className="small">{data.protocol || 'Chronological split from the in-race handoff. No standalone validation split was exported.'}</p></Card>
    </>}
  </div>
}

function ModelConfiguration({ data }) {
  const config = data.config || {}
  const params = config.params || {}
  return <Card title="Model configuration" right={<span className="pill">{data.dataVersion || 'version unavailable'}</span>}>
    <div className="grid-2">
      <div className="table-scroll"><table className="table"><tbody>
        <tr><th>Family</th><td>{config.model || 'N/A'}</td></tr>
        <tr><th>Retraining</th><td>{config.retrain_every === 1 ? 'Before every validation race' : config.retrain_every ?? 'N/A'}</td></tr>
        <tr><th>Weighting</th><td>{config.weighting || 'N/A'}</td></tr>
        <tr><th>Per-lap normalization</th><td>{config.normalise_per_lap ? 'Yes' : 'No'}</td></tr>
        <tr><th>Feature set</th><td>{(config.features || []).join(', ') || 'N/A'} · {data.features?.length || 0} exported columns</td></tr>
      </tbody></table></div>
      <div className="table-scroll"><table className="table"><thead><tr><th>Hyperparameter</th><th>Value</th></tr></thead><tbody>
        {Object.entries(params).map(([name, value]) => <tr key={name}><td><code>{name}</code></td><td>{String(value)}</td></tr>)}
        {!Object.keys(params).length && <tr><td colSpan="2">No artifact parameters were exported.</td></tr>}
      </tbody></table></div>
    </div>
  </Card>
}
