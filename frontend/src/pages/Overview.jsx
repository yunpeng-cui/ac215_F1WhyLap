import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../data/api.js'
import { upcomingRaces, countdown, localTime } from '../data/upcoming.js'

// Home page cards, one per workflow
const FEATURES = [
  { number: '01', icon: '◉', to: '/pre-race', title: 'Pre-Race', text: 'Forecast before lights out.', action: 'Explore' },
  { number: '02', icon: '▶', to: '/live', title: 'Live', text: 'Follow a session as it runs.', action: 'Open' },
  { number: '03', icon: '↻', to: '/replay', title: 'Race Replay', text: 'Rewatch a race lap by lap.', action: 'Replay' },
  { number: '04', icon: '✦', to: '/agent', title: 'Race Agent', text: 'Ask about any race.', action: 'Ask' },
  { number: '05', icon: '⚙', to: '/settings', title: 'Settings', text: 'Set your defaults.', action: 'Configure' },
]

/**
 * The live panel, from the calendar rather than from a constant: `/api/live/status` knows whether
 * a session is running and what is next. The carousel below is the published season calendar,
 * written into the app, with the rounds already run left out.
 */
function LiveNow() {
  const [status, setStatus] = useState(null)

  useEffect(() => {
    const controller = new AbortController()
    api.liveStatus({ signal: controller.signal }).then(setStatus).catch(() => {})
    return () => controller.abort()
  }, [])

  const live = status?.live
  const next = status?.next?.[0]
  const races = upcomingRaces()

  return (
    <section className="live-placeholder">
      <div className="live-heading">
        <div><span className={`live-dot${live ? '' : ' idle'}`} aria-hidden="true" /><h2>Live</h2></div>
        {live && <span className="pill on-air">Live now</span>}
      </div>
      {/* Circuit first: OpenF1's `name` is the session type alone - "Race", "Practice 1" - so on
          its own it says nothing about which weekend is being talked about. */}
      <p className="live-empty">
        {live ? <><b>{live.circuit} {live.name}</b> is running now.</>
          : next ? <>Next up: <b>{next.circuit} {next.name}</b>, {localTime(next.startsAt)} — in {countdown(next.secondsUntilStart)}.</>
            : 'No session scheduled.'}
      </p>
      <div className="row-actions">
        <Link className="btn primary" to="/live">{live ? 'Watch live' : 'Open Live'}</Link>
        <Link className="btn" to="/replay">Watch a replay</Link>
      </div>
      {races.length > 0 && (
        <div className="race-carousel" aria-label="Upcoming races" title="2026 season calendar">
          {races.map((race) => (
            <article className={`upcoming-card ${race.theme}`} key={race.round}
              aria-label={`Round ${race.round}, ${race.name}, ${race.dates}`}>
              <div className="upcoming-art">
                <span>{race.code}</span>
                <div className="upcoming-overlay"><b>{race.name}</b><small>R{race.round} · {race.dates}</small></div>
                <div className="track-line" />
              </div>
            </article>
          ))}
        </div>
      )}
    </section>
  )
}

// Home page: workflow cards + the live panel
export default function Overview() {
  return <div className="stack home-stack">
    <section className="home-intro"><h1>What would you like to do?</h1></section>
    <section className="feature-grid" aria-label="WhyLap workflows">{FEATURES.map((feature) => <Link className="feature-card" to={feature.to} key={feature.title}><div className="feature-card-top"><span>{feature.number} <i aria-hidden="true">{feature.icon}</i></span>{feature.badge && <em>{feature.badge}</em>}</div><h2>{feature.title}</h2><p>{feature.text}</p><b>{feature.action} →</b></Link>)}</section>
    <LiveNow />
  </div>
}
