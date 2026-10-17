import { useState } from 'react'
import { Link } from 'react-router-dom'
import { Card, Notice } from '../components/ui.jsx'

export default function Agent() {
  const [question, setQuestion] = useState('')

  return <div className="stack">
    <div className="page-head"><div><div className="eyebrow">Race Agent · preview</div><h1>Ask with race context</h1><p className="lead">A grounded assistant will explain forecast changes using the selected race, lap and exported model evidence.</p></div></div>
    <div className="grid-2-1">
      <Card className="agent-preview agent-chat-shell">
        <div className="agent-empty"><span className="agent-mark">AI</span><h2>Ask WhyLap</h2><p>Questions will be answered with evidence from the selected race, lap and model snapshot.</p></div>
        <div className="agent-starter-row" aria-label="Example questions">
          {['Why did the win probability change?', 'What happened around the latest pit stop?'].map((prompt) => <button key={prompt} type="button" className="chip btn-chip" onClick={() => setQuestion(prompt)}>{prompt}</button>)}
        </div>
        <form className="agent-composer" onSubmit={(event) => event.preventDefault()}>
          <label className="sr-only" htmlFor="agent-question">Ask a race question</label>
          <textarea id="agent-question" value={question} onChange={(event) => setQuestion(event.target.value)} placeholder="Ask about a driver, lap, strategy, or probability change…" rows="3" />
          <button className="btn primary" type="submit" disabled title="The grounded agent endpoint is not connected yet">Send</button>
        </form>
        <span className="small muted">Preview input only · source-grounded responses are the next integration step.</span>
      </Card>
      <div className="stack">
        <Card title="Planned questions"><ul className="list"><li>Why did this driver's win probability change?</li><li>Which pit stop or position change mattered most?</li><li>How does the current forecast compare with pre-race?</li></ul></Card>
        <Card title="Explore available evidence"><div className="stack compact"><Link className="btn" to="/pre-race">Open pre-race forecasts</Link><Link className="btn" to="/replay">Open race replay</Link></div></Card>
      </div>
    </div>
    <Notice>No generated explanation is shown until a source-grounded agent endpoint is connected.</Notice>
  </div>
}
