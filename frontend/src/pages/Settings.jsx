import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { Card } from '../components/ui.jsx'
import { useAgentPrefs } from '../data/agentPrefs.js'

// Settings page: default pre-race model, playback speed and agent preferences
export default function Settings() {
  const { preRaceModelId, setPreRaceModelId, playbackSpeed, setPlaybackSpeed } = useApp()
  // App settings come from context (useApp); agent settings from this browser's storage (useAgentPrefs)
  const [agentPrefs, setAgentPrefs] = useAgentPrefs()
  return <div className="stack settings-page">
    <div className="page-head"><h1>Settings</h1></div>
    <div className="grid-2">
      <Card title="Model defaults">
        <label className="settings-field"><span><b>Pre-race model</b><small>Default model used when opening a forecast.</small></span><select value={preRaceModelId} onChange={(event) => setPreRaceModelId(event.target.value)}><option value="original">Original · default</option><option value="expanded">Expanded · experiment</option></select></label>
      </Card>
      <Card title="Replay defaults">
        <label className="settings-field"><span><b>Playback speed</b><small>Used the next time Race Replay starts.</small></span><select value={playbackSpeed} onChange={(event) => setPlaybackSpeed(Number(event.target.value))}><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></label>
      </Card>
      <Card title="Race Agent">
        <label className="settings-field"><span><b>Show working flow</b><small>Expand the agent’s steps and API calls under each answer.</small></span><input type="checkbox" checked={agentPrefs.showFlow} onChange={(event) => setAgentPrefs({ showFlow: event.target.checked })} /></label>
        <label className="settings-field"><span><b>Attach race context</b><small>Send the selected race, replay lap and driver with each question.</small></span><input type="checkbox" checked={agentPrefs.useContext} onChange={(event) => setAgentPrefs({ useContext: event.target.checked })} /></label>
      </Card>
    </div>
    <Card title="Developer Center" right={<span className="pill">Team area</span>}><div className="row gap"><Link className="btn" to="/evaluation">Model evaluation</Link><Link className="btn" to="/about">Data &amp; pipeline</Link></div></Card>
  </div>
}
