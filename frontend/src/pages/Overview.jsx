import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { Card, Notice, Stat } from '../components/ui.jsx'

export default function Overview() {
  const { races, changeRace } = useApp()
  const seasons = new Set(races.map((race) => race.season))
  const preRaceCount = races.filter((race) => race.capabilities.preRace).length
  const replayCount = races.filter((race) => race.capabilities.replay).length

  return (
    <div className="stack">
      <section className="hero">
        <div>
          <div className="eyebrow">Race Center</div>
          <h1>Predictions before lights out. Probabilities after every lap.</h1>
          <p className="lead">Explore frozen historical model exports without confusing analysis with a live forecast. Final results stay hidden until you explicitly ask to compare them.</p>
          <div className="row gap">
            <Link to="/pre-race" className="btn primary">Explore pre-race</Link>
            <Link to="/replay" className="btn">Open replay</Link>
          </div>
        </div>
        <div className="stack compact">
          <Card title="Upcoming race"><b>TBD</b><p className="muted small">Upcoming race integration — Coming soon</p></Card>
          <Card title="Live"><span className="pill">No live session connected</span></Card>
        </div>
      </section>

      <div className="stats">
        <Stat label="Historical races" value={races.length || '—'} />
        <Stat label="Seasons" value={seasons.size || '—'} />
        <Stat label="Pre-race ready" value={preRaceCount || '—'} />
        <Stat label="Replay ready" value={replayCount || '—'} />
      </div>

      {!replayCount && races.length > 0 && <Notice kind="warning"><b>Replay artifact missing.</b> The in-race branch contains processing and training code, but its exported predictions were not included in the downloaded ZIP.</Notice>}

      <Card title="Historical catalog" right={<span className="small muted">Union of available data sources</span>}>
        <div className="race-list">
          {races.map((race) => (
            <div className="race-row" key={race.raceId}>
              <div><b>{race.season} · {race.name}</b><div className="small muted">Round {race.round} · {race.raceId}</div></div>
              <div className="capabilities">
                <span className={`pill ${race.capabilities.preRace ? 'pill-green' : ''}`}>Pre-Race {race.capabilities.preRace ? 'ready' : 'unavailable'}</span>
                <span className={`pill ${race.capabilities.replay ? 'pill-green' : ''}`}>Replay {race.capabilities.replay ? 'ready' : 'unavailable'}</span>
              </div>
              <div className="row gap">
                {race.capabilities.preRace ? <Link to="/pre-race" className="btn" onClick={() => changeRace(race.raceId)}>Pre-Race</Link> : <button className="btn" disabled>Pre-Race</button>}
                {race.capabilities.replay ? <Link to="/replay" className="btn" onClick={() => changeRace(race.raceId)}>Replay</Link> : <button className="btn" disabled title="In-race predictions are not installed">Replay</button>}
              </div>
            </div>
          ))}
          {!races.length && <div className="empty">Start the API to load the race catalog.</div>}
        </div>
      </Card>
    </div>
  )
}
