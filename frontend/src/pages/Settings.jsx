import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { Card, Notice } from '../components/ui.jsx'

export default function Settings() {
  const { preRaceModelId, setPreRaceModelId, playbackSpeed, setPlaybackSpeed, showModelNotes, setShowModelNotes } = useApp()
  return <div className="stack settings-page">
    <div className="page-head"><div><div className="eyebrow">Workspace preferences</div><h1>Settings</h1><p className="lead">Choose defaults once. Analysis pages keep race-specific controls close to the data.</p></div></div>
    <div className="grid-2">
      <Card title="Model defaults">
        <label className="settings-field"><span><b>Pre-race model</b><small>Default model used when opening a forecast.</small></span><select value={preRaceModelId} onChange={(event) => setPreRaceModelId(event.target.value)}><option value="original">Original · default</option><option value="expanded">Expanded · experiment</option></select></label>
        <label className="settings-field"><span><b>Show model notes</b><small>Display interpretation reminders alongside predictions.</small></span><input type="checkbox" checked={showModelNotes} onChange={(event) => setShowModelNotes(event.target.checked)} /></label>
      </Card>
      <Card title="Replay defaults">
        <label className="settings-field"><span><b>Playback speed</b><small>Used the next time Race Replay starts.</small></span><select value={playbackSpeed} onChange={(event) => setPlaybackSpeed(Number(event.target.value))}><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
      </Card>
    </div>
    <Card title="Developer Center" right={<span className="pill">Team area</span>}><p className="muted">Evaluation exports, data lineage, model limitations and the engineering roadmap live outside the public product navigation.</p><div className="row gap"><Link className="btn" to="/evaluation">Model evaluation</Link><Link className="btn" to="/about">Data &amp; pipeline</Link></div></Card>
    <Notice>Preferences are stored only in this browser. They do not retrain a model or modify shared artifacts.</Notice>
  </div>
}
