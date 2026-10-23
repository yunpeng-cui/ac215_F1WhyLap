import { Link } from 'react-router-dom'
import { UPCOMING_RACES } from '../data/upcoming.js'

// Home page cards, one per workflow
const FEATURES = [
  { number: '01', icon: '◉', to: '/pre-race', title: 'Pre-Race', text: 'Forecast before lights out.', action: 'Explore' },
  { number: '02', icon: '↻', to: '/replay', title: 'Race Replay', text: 'Follow probability changes lap by lap.', action: 'Replay' },
  { number: '03', icon: '✦', to: '/agent', title: 'Race Agent', text: 'Ask questions with race context.', action: 'Ask' },
  { number: '04', icon: '⚙', to: '/settings', title: 'Settings', text: 'Set your model and playback defaults.', action: 'Configure' },
]

// Home page: workflow cards + a 'Live' placeholder (no live data connected yet)
export default function Overview() {
  return <div className="stack home-stack">
    <section className="home-intro"><h1>Choose a workflow</h1><p>Forecast before a race, replay every lap, or explore with the race agent.</p></section>
    <section className="feature-grid" aria-label="WhyLap workflows">{FEATURES.map((feature) => <Link className="feature-card" to={feature.to} key={feature.title}><div className="feature-card-top"><span>{feature.number} <i aria-hidden="true">{feature.icon}</i></span>{feature.badge && <em>{feature.badge}</em>}</div><h2>{feature.title}</h2><p>{feature.text}</p><b>{feature.action} →</b></Link>)}</section>
    <section className="live-placeholder"><div className="live-heading"><div><span className="live-dot" aria-hidden="true" /><h2>Live</h2></div><span className="pill">No live race</span></div><p className="live-empty">When a race is live, open real-time predictions here. For now, here is what is coming up.</p><div className="race-carousel" aria-label="Upcoming races">{UPCOMING_RACES.map((race) => <article className={`upcoming-card ${race.theme}`} key={race.round} aria-label={`Round ${race.round}, ${race.name}, ${race.dates}`}><div className="upcoming-art"><span>{race.code}</span><div className="upcoming-overlay"><b>{race.name}</b><small>R{race.round} · {race.dates}</small></div><div className="track-line" /></div></article>)}</div></section>
  </div>
}
