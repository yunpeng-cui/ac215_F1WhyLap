import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../data/api.js'
import { Card, Notice } from '../components/ui.jsx'

// Pipeline steps shown on the page, in order
const STEPS = [
  ['Collect', 'FastF1 historical results, qualifying, laps and weather'],
  ['Process', 'Versioned pre-race and in-race feature tables'],
  ['Train', 'Frozen estimators with chronological splits'],
  ['Export', 'Parquet predictions and JSON metrics'],
  ['Serve', 'Read-only, allowlisted historical API'],
  ['Explore', 'React product backed by frozen model exports'],
]

// Developer Center page: installed artifacts, pipeline overview, limits and roadmap (static content)
export default function DataPage() {
  const [releaseModels, setReleaseModels] = useState([])
  useEffect(() => {
    api.models('inRace').then((rows) => setReleaseModels(rows.filter((row) => row.release))).catch(() => {})
  }, [])
  return <div className="stack">
    <div className="page-head"><div><div className="eyebrow">Developer Center</div><h1>Data, pipeline and limits</h1></div><div className="seg"><Link className="dev-tab" to="/evaluation">Evaluation</Link><Link className="dev-tab active" to="/about">Data &amp; pipeline</Link></div></div>
    <div className="grid-3">
      <Card title="Pre-Race v0.2" right={<span className="pill pill-green">Installed</span>}><b>2018–2025</b><p className="small muted">3,435 driver-race rows · 172 races · Original and Expanded exports. Missing raw race: 2018 R14.</p></Card>
      <Card title="In-Race release v0.4" right={<span className="pill pill-green">3 candidates</span>}><b>2024 expanding-window validation</b><p className="small muted">Conditional logit, LightGBM and EBM. Each validation race was predicted by a model trained only on strictly earlier races.</p></Card>
      <Card title="Live / simulated live" right={<span className="pill pill-green">Prototype</span>}><b>Incremental, lap-gated views</b><p className="small muted">Simulated Live uses frozen historical artifacts; the live runner writes the same snapshot contract during an active session.</p></Card>
    </div>
    <Card title="In-race release model configurations" right={<Link className="btn" to="/evaluation">Compare evaluation</Link>}>
      <div className="grid-3">
        {releaseModels.map((model) => <ModelCard model={model} key={model.id} />)}
        {!releaseModels.length && <p className="small muted">Loading artifact manifests…</p>}
      </div>
    </Card>
    <Card title="Versioned data path"><div className="pipeline">{STEPS.map(([title, text], index) => <div className="pipeline-step" key={title}><span className="step-index">{index + 1}</span><div><b>{title}</b><p>{text}</p></div></div>)}</div></Card>
    <div className="grid-2">
      <Card title="Interpretation limits"><ul className="list"><li>Predicted finishing position is continuous; it is not a forced unique ranking.</li><li>Pre-race win and podium probabilities are marginal and not normalized across the field.</li><li>In-race exported probabilities must be read as produced, without browser re-normalization.</li><li>Probability deltas describe model movement; they are not causal explanations or SHAP values.</li><li>Historical outcomes are requested separately and only after an explicit user action.</li></ul></Card>
      <Card title="Roadmap"><ul className="list"><li>Validate the live runner against a complete race weekend.</li><li>Publish explanation packs for more than the current demonstration race.</li><li>Connect a future-race feature builder before publishing upcoming forecasts.</li><li>Monitor calibration and drift after each new race.</li><li>Promote the Race Agent only after automated grounding and spoiler-gate tests pass.</li></ul></Card>
    </div>
    <Notice>WhyLap is a research product for model inspection and historical race analysis. It does not predict DNF and is not betting advice.</Notice>
  </div>
}

function ModelCard({ model }) {
  const params = model.config?.params || {}
  return <div className="model-config-card">
    <div className="row between"><b>{model.config?.model || model.name}</b><span className={`pill ${model.available ? 'pill-green' : ''}`}>{model.available ? 'Installed' : 'Unavailable'}</span></div>
    <p className="small muted">{model.description}</p>
    <dl className="model-config-list">
      <div><dt>Artifact</dt><dd><code>{model.version}</code></dd></div>
      <div><dt>Data</dt><dd>{model.dataVersion || 'N/A'} · {model.period || 'N/A'}</dd></div>
      <div><dt>Protocol</dt><dd>Retrain every {model.config?.retrain_every || 'N/A'} race · {model.config?.weighting || 'N/A'} weighting</dd></div>
      <div><dt>Features</dt><dd>{model.features?.length || 0} columns · {(model.config?.features || []).join(', ') || 'N/A'}</dd></div>
      {Object.entries(params).map(([name, value]) => <div key={name}><dt><code>{name}</code></dt><dd>{String(value)}</dd></div>)}
    </dl>
  </div>
}
