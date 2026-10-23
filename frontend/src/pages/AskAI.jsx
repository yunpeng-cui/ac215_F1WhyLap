import { useApp } from '../App.jsx'
import { DRIVERS } from '../data/mock.js'
import ChatPanel from '../components/ChatPanel.jsx'
import { Card, Tyre, pct } from '../components/ui.jsx'

// LEGACY (first wireframe): no longer routed (replaced by pages/Agent.jsx). It expects the old mock
// context (sim, driver) and imports Tyre, which ui.jsx no longer exports, so it would not run as is.
export default function AskAI() {
  const { sim, lap, setLap, driver, setDriver } = useApp()
  const s = sim.laps[lap]
  const row = s.standings.find((r) => r.code === driver)

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Ask the AI</h1>
      </div>
      <div className="grid-2-1">
        <Card className="chat-big">
          <ChatPanel />
        </Card>
        <Card title="Context">
          <label className="field">
            <span className="small muted">Lap</span>
            <div className="row gap">
              <input type="range" min={0} max={sim.race.laps} value={lap} onChange={(e) => setLap(+e.target.value)} className="slider" />
              <b>L{lap}</b>
            </div>
          </label>
          <label className="field">
            <span className="small muted">Driver</span>
            <select value={driver} onChange={(e) => setDriver(e.target.value)}>
              {DRIVERS.map((d) => (
                <option key={d.code} value={d.code}>
                  {d.code} · {d.name}
                </option>
              ))}
            </select>
          </label>
          {row && !row.dnf ? (
            <div className="kv small">
              <span>Position</span>
              <b>P{row.pos}</b>
              <span>Win</span>
              <b>{pct(s.probs[driver].win)}</b>
              <span>Podium</span>
              <b>{pct(s.probs[driver].podium)}</b>
              <span>Tyre</span>
              <b>
                <Tyre compound={row.compound} age={row.tyreAge} />
              </b>
            </div>
          ) : (
            <div className="small muted">Retired</div>
          )}
        </Card>
      </div>
    </div>
  )
}
