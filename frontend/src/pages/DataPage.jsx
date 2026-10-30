import { Link } from 'react-router-dom'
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
  return <div className="stack">
    <div className="page-head"><div><div className="eyebrow">Developer Center</div><h1>Data, pipeline and limits</h1></div><div className="seg"><Link className="dev-tab" to="/evaluation">Evaluation</Link><Link className="dev-tab active" to="/about">Data &amp; pipeline</Link></div></div>
    <div className="grid-3">
      <Card title="Pre-Race v0.2" right={<span className="pill pill-green">Installed</span>}><b>2018–2025</b><p className="small muted">3,435 driver-race rows · 172 races · Original and Expanded exports. Missing raw race: 2018 R14.</p></Card>
      <Card title="In-Race logreg v0.2" right={<span className="pill pill-green">Installed</span>}><b>2018–2025</b><p className="small muted">187,139 driver-lap snapshots · 170 races · chronological 124/46 train/test race split.</p></Card>
      <Card title="Live / upcoming" right={<span className="pill">Roadmap</span>}><b>Not connected</b><p className="small muted">No live ingestion or future-race entrant feature builder is presented as complete.</p></Card>
    </div>
    <Card title="Versioned data path"><div className="pipeline">{STEPS.map(([title, text], index) => <div className="pipeline-step" key={title}><span className="step-index">{index + 1}</span><div><b>{title}</b><p>{text}</p></div></div>)}</div></Card>
    <div className="grid-2">
      <Card title="Interpretation limits"><ul className="list"><li>Predicted finishing position is continuous; it is not a forced unique ranking.</li><li>Pre-race win and podium probabilities are marginal and not normalized across the field.</li><li>In-race exported probabilities must be read as produced, without browser re-normalization.</li><li>Probability deltas describe model movement; they are not causal explanations or SHAP values.</li><li>Historical outcomes are requested separately and only after an explicit user action.</li></ul></Card>
      <Card title="Roadmap"><ul className="list"><li>Install the in-race v0.2 prediction and metrics exports.</li><li>Add verified event timelines when event time semantics are available.</li><li>Connect a future-race feature builder before publishing upcoming forecasts.</li><li>Evaluate SHAP or another faithful explanation layer.</li><li>Add live OpenF1 ingestion and an LLM interface only after source grounding.</li></ul></Card>
    </div>
    <Notice>WhyLap is a research product for model inspection and historical race analysis. It does not predict DNF and is not betting advice.</Notice>
  </div>
}
