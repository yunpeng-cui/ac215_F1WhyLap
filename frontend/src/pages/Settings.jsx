import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { Card } from '../components/ui.jsx'
import { useAgentPrefs } from '../data/agentPrefs.js'
import { useMlFamiliarity } from '../data/mlFamiliarity.js'

// Settings page: default pre-race model, playback speed and agent preferences
export default function Settings() {
  const { preRaceModelId, setPreRaceModelId, playbackSpeed, setPlaybackSpeed } = useApp()
  // App settings come from context (useApp); agent settings from this browser's storage (useAgentPrefs)
  const [agentPrefs, setAgentPrefs] = useAgentPrefs()
  const [familiarity, setFamiliarity] = useMlFamiliarity()
  const familiar = familiarity === 'familiar'
  return <div className="stack settings-page">
    <div className="page-head"><h1>Settings</h1></div>
    <div className="grid-2">
      <Card title="Model defaults">
        <label className="settings-field"><span><b>Pre-race model</b><small>Default model used when opening a forecast.</small></span><select value={preRaceModelId} onChange={(event) => setPreRaceModelId(event.target.value)}>{familiar
          ? <><option value="original">Original · default</option><option value="expanded">Expanded · experiment</option></>
          : <><option value="original">Simple · default</option><option value="expanded">Complex</option></>}</select></label>
      </Card>
      <Card title="Machine learning">
        <label className="settings-field"><span><b>How familiar are you with ML?</b><small>{familiar
          ? 'Model names (conditional logit, EBM, LightGBM) and method notes are shown.'
          : 'Models are labelled Simple, Complex and More complex, and method notes are hidden.'}</small></span>
          <select value={familiarity} onChange={(event) => setFamiliarity(event.target.value)}>
            <option value="new">Not familiar · default</option>
            <option value="familiar">Familiar</option>
          </select></label>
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
