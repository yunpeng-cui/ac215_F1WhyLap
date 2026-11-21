import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { Card } from '../components/ui.jsx'
import { useAgentPrefs } from '../data/agentPrefs.js'
import { useAdvanced } from '../data/mlFamiliarity.js'

// Settings page: default pre-race model, playback speed, the advanced view and agent preferences
export default function Settings() {
  const { preRaceModelId, setPreRaceModelId, playbackSpeed, setPlaybackSpeed } = useApp()
  // App settings come from context (useApp); agent settings from this browser's storage (useAgentPrefs)
  const [agentPrefs, setAgentPrefs] = useAgentPrefs()
  const [advanced, setAdvanced] = useAdvanced()
  return <div className="stack settings-page">
    <div className="page-head"><h1>Settings</h1></div>
    <div className="grid-2">
      <Card title="Display">
        <label className="settings-field"><span><b>Show advanced view</b><small>Model names and technical notes on every page.</small></span><input type="checkbox" checked={advanced} onChange={(event) => setAdvanced(event.target.checked)} /></label>
      </Card>
      <Card title="Pre-Race">
        <label className="settings-field"><span><b>Default model</b></span><select value={preRaceModelId} onChange={(event) => setPreRaceModelId(event.target.value)}>{advanced
          ? <><option value="original">Original · default</option><option value="expanded">Expanded · experiment</option></>
          : <><option value="original">Simple</option><option value="expanded">Complex</option></>}</select></label>
      </Card>
      <Card title="Race Replay">
        <label className="settings-field"><span><b>Playback speed</b></span><select value={playbackSpeed} onChange={(event) => setPlaybackSpeed(Number(event.target.value))}><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option><option value="8">8×</option></select></label>
      </Card>
      <Card title="Race Agent">
        <label className="settings-field"><span><b>Use the race I’m viewing</b><small>Sends the selected race with each question.</small></span><input type="checkbox" checked={agentPrefs.useContext} onChange={(event) => setAgentPrefs({ useContext: event.target.checked })} /></label>
        {advanced && <label className="settings-field"><span><b>Show working flow</b><small>Expand the agent’s steps and API calls under each answer.</small></span><input type="checkbox" checked={agentPrefs.showFlow} onChange={(event) => setAgentPrefs({ showFlow: event.target.checked })} /></label>}
      </Card>
    </div>
    {advanced && <Card title="Developer Center"><div className="row gap"><Link className="btn" to="/evaluation">Model evaluation</Link><Link className="btn" to="/about">Data &amp; pipeline</Link></div></Card>}
  </div>
}
