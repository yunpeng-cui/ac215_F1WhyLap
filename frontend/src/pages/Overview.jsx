import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { Card, DriverTag, pct } from '../components/ui.jsx'

const TILES = [
  { n: '01', title: 'Pre race forecast', to: '/pre-race' },
  { n: '02', title: 'Lap by lap replay', to: '/replay' },
  { n: '03', title: 'Ask the AI', to: '/ask' },
  { n: '04', title: 'Evaluation', to: '/evaluation' },
  { n: '05', title: 'Data', to: '/data' },
]

export default function Overview() {
  const { sim } = useApp()
  const s0 = sim.laps[0]
  const fav = [...s0.standings].sort((a, b) => s0.probs[b.code].win - s0.probs[a.code].win).slice(0, 3)

  return (
    <div className="stack">
      <section className="hero">
        <div>
          <h1>Who wins, and why.</h1>
          <div className="row gap" style={{ marginTop: 20 }}>
            <Link to="/replay" className="btn primary">
              Start replay
            </Link>
            <Link to="/pre-race" className="btn">
              Pre race forecast
            </Link>
          </div>
        </div>
        <Card title={`${sim.race.name} ${sim.race.season}`} className="hero-card">
          {fav.map((r, i) => (
            <div key={r.code} className="fav-row">
              <span className="rank">{i + 1}</span>
              <DriverTag code={r.code} full />
              <span className="grow" />
              <b>{pct(s0.probs[r.code].win)}</b>
            </div>
          ))}
        </Card>
      </section>

      <div className="grid-5">
        {TILES.map((o) => (
          <Link to={o.to} key={o.n} className="obj">
            <div className="obj-n">{o.n}</div>
            <div className="obj-title">{o.title} →</div>
          </Link>
        ))}
      </div>
    </div>
  )
}
