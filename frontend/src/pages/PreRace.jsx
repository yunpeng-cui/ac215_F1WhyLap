import { useState } from 'react'
import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { DRIVER_MAP, PRE_RACE_FEATURES } from '../data/mock.js'
import { Attribution, Bar, Card, DriverTag, Stat, pct } from '../components/ui.jsx'

export default function PreRace() {
  const { sim, driver, setDriver, setLap } = useApp()
  const s0 = sim.laps[0]
  const [sort, setSort] = useState('win')
  const rows = [...s0.standings].sort((a, b) => (sort === 'grid' ? a.gridPos - b.gridPos : s0.probs[b.code][sort] - s0.probs[a.code][sort]))
  const fav = [...s0.standings].sort((a, b) => s0.probs[b.code].win - s0.probs[a.code].win)[0]
  const sel = s0.standings.find((r) => r.code === driver)

  // mock local explanation for the selected driver
  const local = [
    { name: `Grid P${sel.gridPos}`, value: (10 - sel.gridPos) * 0.012 },
    { name: 'Quali pace', value: (DRIVER_MAP[driver].strength - 0.8) * 0.3 },
    { name: 'Team form', value: (DRIVER_MAP[driver].strength - 0.82) * 0.15 },
    { name: 'Circuit', value: sim.race.overtaking < 0.3 ? (sel.gridPos <= 3 ? 0.03 : -0.02) : 0.004 },
    { name: 'Rain', value: sim.race.rain ? -0.01 : 0 },
  ].filter((f) => Math.abs(f.value) > 0.001)

  return (
    <div className="stack">
      <div className="page-head">
        <h1>Pre race forecast</h1>
        <Link to="/replay" className="btn primary" onClick={() => setLap(0)}>
          Replay →
        </Link>
      </div>

      <div className="stats">
        <Stat label="Favourite" value={<>{fav.code} {pct(s0.probs[fav.code].win)}</>} />
        <Stat label="Pole" value={s0.standings[0].code} />
        <Stat label="Weather" value={sim.race.rain ? 'Rain' : 'Dry'} />
        <Stat label="Overtaking" value={sim.race.overtaking < 0.3 ? 'Hard' : sim.race.overtaking < 0.7 ? 'Medium' : 'Easy'} />
      </div>

      <div className="grid-2-1">
        <Card
          title="Predictions"
          right={
            <div className="seg small">
              {[
                ['win', 'Win'],
                ['podium', 'Podium'],
                ['grid', 'Grid'],
              ].map(([k, l]) => (
                <button key={k} className={sort === k ? 'on' : ''} onClick={() => setSort(k)}>
                  {l}
                </button>
              ))}
            </div>
          }
        >
          <table className="table">
            <thead>
              <tr>
                <th>Driver</th>
                <th>Grid</th>
                <th>Finish</th>
                <th style={{ width: '28%' }}>Win</th>
                <th style={{ width: '28%' }}>Podium</th>
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.code} className={r.code === driver ? 'sel' : ''} onClick={() => setDriver(r.code)}>
                  <td>
                    <DriverTag code={r.code} />
                  </td>
                  <td>P{r.gridPos}</td>
                  <td>P{Math.round(s0.probs[r.code].expPos)}</td>
                  <td>
                    <div className="bar-cell">
                      <Bar value={s0.probs[r.code].win} max={0.6} color={DRIVER_MAP[r.code].color} />
                      <span>{pct(s0.probs[r.code].win)}</span>
                    </div>
                  </td>
                  <td>
                    <div className="bar-cell">
                      <Bar value={s0.probs[r.code].podium} color={DRIVER_MAP[r.code].color} />
                      <span>{pct(s0.probs[r.code].podium)}</span>
                    </div>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </Card>

        <div className="stack">
          <Card title={<>Why <DriverTag code={driver} /></>}>
            <Attribution factors={local} unit="pts" />
          </Card>
          <Card title="Top factors">
            {PRE_RACE_FEATURES.map((f) => (
              <div key={f.name} className="feat-row">
                <span className="small">{f.name}</span>
                <Bar value={f.value} max={0.35} color="var(--ink-2)" />
                <span className="small muted">{Math.round(f.value * 100)}%</span>
              </div>
            ))}
          </Card>
        </div>
      </div>
    </div>
  )
}
