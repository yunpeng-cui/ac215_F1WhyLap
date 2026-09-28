import { useEffect, useMemo, useState } from 'react'
import { useApp } from '../App.jsx'
import ProbChart from '../components/ProbChart.jsx'
import ChatPanel from '../components/ChatPanel.jsx'
import { Attribution, Card, DriverTag, Tyre, pct } from '../components/ui.jsx'

const EVENT_ICON = { pit: 'PIT', sc: 'SC', weather: 'WX', overtake: 'OVT', lead: 'P1', dnf: 'DNF' }

export default function Replay() {
  const { sim, lap, setLap, driver, setDriver } = useApp()
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(1)
  const [metric, setMetric] = useState('win')
  const N = sim.race.laps
  const s = sim.laps[lap]
  const prev = sim.laps[Math.max(0, lap - 1)]

  useEffect(() => {
    if (!playing) return
    if (lap >= N) {
      setPlaying(false)
      return
    }
    const t = setTimeout(() => setLap(lap + 1), 900 / speed)
    return () => clearTimeout(t)
  }, [playing, lap, speed, N, setLap])

  // drivers to plot: top 5 by current probability, plus selected
  const plotCodes = useMemo(() => {
    const top = [...s.standings].filter((r) => !r.dnf).sort((a, b) => s.probs[b.code][metric] - s.probs[a.code][metric]).slice(0, 5).map((r) => r.code)
    return top.includes(driver) ? top : [...top, driver]
  }, [s, driver, metric])

  const feed = useMemo(
    () =>
      sim.laps
        .slice(1, lap + 1)
        .flatMap((x) => x.events.map((e) => ({ ...e, lap: x.lap })))
        .reverse()
        .slice(0, 40),
    [sim, lap]
  )

  const dWin = s.probs[driver].win - prev.probs[driver].win
  const biggest = useMemo(() => {
    if (lap === 0) return []
    return s.standings
      .map((r) => ({ code: r.code, d: s.probs[r.code].win - prev.probs[r.code].win }))
      .sort((a, b) => Math.abs(b.d) - Math.abs(a.d))
      .slice(0, 3)
  }, [s, prev, lap])

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Race replay</h1>
        <div className="status-pills">
          <span className={`pill ${s.track === 'SC' ? 'pill-sc' : 'pill-green'}`}>{s.track === 'SC' ? 'SAFETY CAR' : lap === 0 ? 'PRE RACE' : 'GREEN'}</span>
          <span className={`pill ${s.rain ? 'pill-rain' : ''}`}>
            {s.rain ? 'Rain' : 'Dry'} · {s.weather.trackTemp}°C
          </span>
        </div>
      </div>

      <Card className="transport">
        <div className="transport-row">
          <button className="btn" onClick={() => setLap(0)} aria-label="Start">
            ⏮
          </button>
          <button className="btn" onClick={() => setLap(Math.max(0, lap - 1))} aria-label="Previous lap">
            ◀
          </button>
          <button className="btn primary play" onClick={() => (lap >= N ? (setLap(0), setPlaying(true)) : setPlaying(!playing))}>
            {playing ? '❚❚ Pause' : '▶ Play'}
          </button>
          <button className="btn" onClick={() => setLap(Math.min(N, lap + 1))} aria-label="Next lap">
            ▶
          </button>
          <div className="lap-counter">
            <span className="muted small">LAP</span>
            <b>{lap}</b>
            <span className="muted">/ {N}</span>
          </div>
          <input type="range" min={0} max={N} value={lap} onChange={(e) => setLap(+e.target.value)} className="slider" aria-label="Lap" />
          <select value={speed} onChange={(e) => setSpeed(+e.target.value)} aria-label="Speed">
            <option value={0.5}>0.5×</option>
            <option value={1}>1×</option>
            <option value={2}>2×</option>
            <option value={4}>4×</option>
          </select>
        </div>
      </Card>

      <div className="replay-grid">
        <Card title="Timing" className="tower">
          <table className="table tight">
            <thead>
              <tr>
                <th>P</th>
                <th>Driver</th>
                <th>Gap</th>
                <th>Tyre</th>
                <th>Pit</th>
                <th>Win</th>
                <th>Δ</th>
              </tr>
            </thead>
            <tbody>
              {s.standings.map((r) => {
                const d = s.probs[r.code].win - prev.probs[r.code].win
                const moved = (prev.standings.find((x) => x.code === r.code)?.pos ?? r.pos) - r.pos
                return (
                  <tr key={r.code} className={`${r.code === driver ? 'sel' : ''} ${r.dnf ? 'dnf' : ''}`} onClick={() => setDriver(r.code)}>
                    <td>
                      {r.pos}
                      {lap > 0 && moved !== 0 && !r.dnf && <span className={moved > 0 ? 'up' : 'down'}>{moved > 0 ? '▲' : '▼'}</span>}
                    </td>
                    <td>
                      <DriverTag code={r.code} />
                      {r.pitThisLap && <span className="mini-tag">PIT</span>}
                    </td>
                    <td className="small">{r.dnf ? 'DNF' : r.pos === 1 ? (lap === 0 ? 'Pole' : 'Leader') : `+${r.gap.toFixed(1)}`}</td>
                    <td>{!r.dnf && <Tyre compound={r.compound} age={r.tyreAge} />}</td>
                    <td className="small">{r.stops}</td>
                    <td className="small">
                      <b>{pct(s.probs[r.code].win)}</b>
                    </td>
                    <td className={`small ${d > 0.004 ? 'pos-t' : d < -0.004 ? 'neg-t' : 'muted'}`}>{lap === 0 ? '' : `${d >= 0 ? '+' : ''}${(d * 100).toFixed(0)}`}</td>
                  </tr>
                )
              })}
            </tbody>
          </table>
        </Card>

        <div className="stack">
          <Card
            title={metric === 'win' ? 'Win probability' : 'Podium probability'}
            right={
              <div className="seg small">
                <button className={metric === 'win' ? 'on' : ''} onClick={() => setMetric('win')}>
                  Win
                </button>
                <button className={metric === 'podium' ? 'on' : ''} onClick={() => setMetric('podium')}>
                  Podium
                </button>
              </div>
            }
          >
            <ProbChart laps={sim.laps} codes={plotCodes} currentLap={lap} metric={metric} onPickLap={setLap} highlight={driver} />
          </Card>

          <div className="grid-2">
            <Card
              title={
                <>
                  Why <DriverTag code={driver} />
                  {lap > 0 && (
                    <span className={`small ${dWin >= 0 ? 'pos-t' : 'neg-t'}`}>
                      {dWin >= 0 ? '+' : ''}
                      {(dWin * 100).toFixed(1)} pts
                    </span>
                  )}
                </>
              }
            >
              {lap > 0 ? <Attribution factors={s.attributions[driver]} unit="pts" /> : <div className="muted small">Press play</div>}
            </Card>

            <Card title="Biggest swings">
              {biggest.length === 0 && <div className="muted small">Press play</div>}
              {biggest.map((b) => (
                <div key={b.code} className="swing" onClick={() => setDriver(b.code)}>
                  <DriverTag code={b.code} />
                  <span className="grow" />
                  <span className={`swing-val ${b.d >= 0 ? 'pos-t' : 'neg-t'}`}>
                    {b.d >= 0 ? '+' : ''}
                    {(b.d * 100).toFixed(1)} pts
                  </span>
                </div>
              ))}
            </Card>
          </div>
        </div>

        <div className="stack">
          <Card title="Race feed" className="feed-card">
            <div className="feed">
              {feed.length === 0 && <div className="muted small">No events yet</div>}
              {feed.map((e, i) => (
                <div key={i} className="feed-row" onClick={() => setLap(e.lap)}>
                  <span className="feed-lap">L{e.lap}</span>
                  <span className={`feed-type t-${e.type}`}>{EVENT_ICON[e.type]}</span>
                  <span className="small">{e.text}</span>
                </div>
              ))}
            </div>
          </Card>
          <Card title="Ask why" className="chat-card">
            <ChatPanel compact />
          </Card>
        </div>
      </div>
    </div>
  )
}
