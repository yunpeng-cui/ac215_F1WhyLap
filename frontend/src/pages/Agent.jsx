import { Link } from 'react-router-dom'
import { Card, Notice } from '../components/ui.jsx'

export default function Agent() {
  return <div className="stack">
    <div className="page-head"><div><div className="eyebrow">Race Agent · preview</div><h1>Ask with race context</h1><p className="lead">A grounded assistant will explain forecast changes using the selected race, lap and exported model evidence.</p></div></div>
    <div className="grid-2-1">
      <Card className="agent-preview">
        <div className="agent-empty"><span className="agent-mark">AI</span><h2>Context first, answers second.</h2><p>The conversational layer is intentionally not connected yet. The next version will cite the same snapshots and model exports shown in Pre-Race and Replay.</p><button className="btn primary" disabled>Agent connection coming next</button></div>
      </Card>
      <div className="stack">
        <Card title="Planned questions"><ul className="list"><li>Why did this driver's win probability change?</li><li>Which pit stop or position change mattered most?</li><li>How does the current forecast compare with pre-race?</li></ul></Card>
        <Card title="Explore available evidence"><div className="stack compact"><Link className="btn" to="/pre-race">Open pre-race forecasts</Link><Link className="btn" to="/replay">Open race replay</Link></div></Card>
      </div>
    </div>
    <Notice>No generated explanation is shown until a source-grounded agent endpoint is connected.</Notice>
  </div>
}
