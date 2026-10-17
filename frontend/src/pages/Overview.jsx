import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { Card, Notice, Stat } from '../components/ui.jsx'
import { UPCOMING_RACES } from '../data/upcoming.js'

const FEATURES = [
  { number: '01', to: '/pre-race', title: 'Pre-Race', text: 'Compare frozen forecasts before lights out.', action: 'Explore forecasts' },
  { number: '02', to: '/replay', title: 'In-Race Replay', text: 'Watch win and podium probabilities evolve lap by lap.', action: 'Start replay' },
  { number: '03', to: '/agent', title: 'Race Agent', text: 'Ask grounded questions about the selected race context.', action: 'View preview', badge: 'Preview' },
  { number: '04', to: '/settings', title: 'Settings', text: 'Set model, playback and analysis preferences.', action: 'Open settings' },
]

export default function Overview() {
  const { races, changeRace } = useApp()
  const seasons = new Set(races.map((race) => race.season))
  const preRaceCount = races.filter((race) => race.capabilities.preRace).length
  const replayCount = races.filter((race) => race.capabilities.replay).length

  return <div className="stack home-stack">
    <section className="hero hero-v2">
      <div><div className="eyebrow">Race intelligence, with a timestamp</div><h1>See the race before it starts—and how the story changes every lap.</h1><p className="lead">WhyLap turns historical model exports into a spoiler-safe workspace for forecasts, replay and evidence-grounded analysis.</p><div className="row gap"><Link to="/pre-race" className="btn primary">Explore pre-race</Link><Link to="/replay" className="btn">Open replay</Link></div></div>
      <div className="hero-visual" aria-label="WhyLap product status"><span className="hero-kicker">HISTORICAL MODE</span><strong>{races.length || '—'}</strong><span>races indexed</span><div className="hero-track"><i /><i /><i /><i /><i /></div><small>Live connection is the next product phase.</small></div>
    </section>

    <section><div className="section-heading"><div><div className="eyebrow">Choose a workflow</div><h2>What do you want to explore?</h2></div></div><div className="feature-grid">{FEATURES.map((feature) => <Link className="feature-card" to={feature.to} key={feature.title}><div className="feature-card-top"><span>{feature.number}</span>{feature.badge && <em>{feature.badge}</em>}</div><h3>{feature.title}</h3><p>{feature.text}</p><b>{feature.action} →</b></Link>)}</div></section>

    <section><div className="section-heading"><div><div className="eyebrow">Coming up</div><h2>Next races on the 2026 calendar</h2></div><span className="small muted">Static schedule snapshot · not a live forecast</span></div><div className="race-carousel" aria-label="Upcoming races">{UPCOMING_RACES.map((race) => <article className={`upcoming-card ${race.theme}`} key={race.round}><div className="upcoming-art"><span>{race.code}</span><div className="track-line" /></div><div className="upcoming-copy"><span className="small">ROUND {race.round} · {race.dates}</span><h3>{race.name}</h3><p>{race.city}, {race.country}</p></div></article>)}</div></section>

    <div className="stats"><Stat label="Historical races" value={races.length || '—'} /><Stat label="Seasons" value={seasons.size || '—'} /><Stat label="Pre-race ready" value={preRaceCount || '—'} /><Stat label="Replay ready" value={replayCount || '—'} /></div>
    {!replayCount && races.length > 0 && <Notice kind="warning"><b>Replay artifact missing.</b> Install the exported in-race predictions to enable historical playback.</Notice>}
    <Card title="Historical catalog" right={<span className="small muted">Available model exports</span>}><div className="race-list">{races.map((race) => <div className="race-row" key={race.raceId}><div><b>{race.season} · {race.name}</b><div className="small muted">Round {race.round}</div></div><div className="capabilities"><span className={`pill ${race.capabilities.preRace ? 'pill-green' : ''}`}>Pre-Race {race.capabilities.preRace ? 'ready' : 'unavailable'}</span><span className={`pill ${race.capabilities.replay ? 'pill-green' : ''}`}>Replay {race.capabilities.replay ? 'ready' : 'unavailable'}</span></div><div className="row gap">{race.capabilities.preRace ? <Link to="/pre-race" className="btn" onClick={() => changeRace(race.raceId)}>Pre-Race</Link> : <button className="btn" disabled>Pre-Race</button>}{race.capabilities.replay ? <Link to="/replay" className="btn" onClick={() => changeRace(race.raceId)}>Replay</Link> : <button className="btn" disabled>Replay</button>}</div></div>)}{!races.length && <div className="empty">Start the API to load the race catalog.</div>}</div></Card>
  </div>
}
