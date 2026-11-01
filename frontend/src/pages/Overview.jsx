import { useEffect, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../data/api.js'
import { UPCOMING_RACES, countdown, localTime } from '../data/upcoming.js'

// Home page cards, one per workflow
const FEATURES = [
  { number: '01', icon: '◉', to: '/pre-race', title: 'Pre-Race', text: 'Forecast before lights out.', action: 'Explore' },
  { number: '02', icon: '▶', to: '/live', title: 'Live', text: 'Follow a session as it runs.', action: 'Open' },
  { number: '03', icon: '↻', to: '/replay', title: 'Race Replay', text: 'Follow probability changes lap by lap.', action: 'Replay' },
  { number: '04', icon: '✦', to: '/agent', title: 'Race Agent', text: 'Ask questions with race context.', action: 'Ask' },
  { number: '05', icon: '⚙', to: '/settings', title: 'Settings', text: 'Set your model and playback defaults.', action: 'Configure' },
]

/**
 * The live panel, from the calendar rather than from a constant.
 *
 * This said "No live race" unconditionally, under a hand-written list of 2026 rounds. It was
 * therefore wrong in both directions: it said nothing was running while a session was, and it
 * offered no way into the live page from the home page at all. `/api/live/status` already knew
 * the answer; nothing was asking it.
 *
 * The static carousel below is kept and still labelled as a fixed calendar - it is the shape of
 * the season, not a claim about what is happening now.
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

  return (
    <section className="live-placeholder">
      <div className="live-heading">
        <div><span className="live-dot" aria-hidden="true" /><h2>Live</h2></div>
        <span className={`pill${live ? ' on-air' : ''}`}>
          {live ? 'Session in progress' : next ? `Next in ${countdown(next.secondsUntilStart)}` : 'No live race'}
        </span>
      </div>
      {live ? (
        <p className="live-empty">
          {/* Circuit first: OpenF1's `name` is the session type alone - "Race", "Practice 1" -
              so on its own it says nothing about which weekend is being talked about. */}
          <b>{live.circuit} {live.name}</b> is running now. Open the live page to follow it.
        </p>
      ) : next ? (
        <p className="live-empty">
          Next up: <b>{next.circuit} {next.name}</b>, {localTime(next.startsAt)} — in{' '}
          {countdown(next.secondsUntilStart)}. The live page carries the countdown, the qualifying
          order and the models once the session starts.
        </p>
      ) : (
        <p className="live-empty">
          When a race is live, open real-time predictions here. For now, here is what is coming up.
        </p>
      )}
      <div className="row-actions">
        <Link className="btn primary" to="/live">{live ? 'Follow it live' : 'Open the live page'}</Link>
        <Link className="btn" to="/live/simulated">Watch a past race as if live</Link>
      </div>
      <div className="race-carousel" aria-label="Upcoming races">
        {UPCOMING_RACES.map((race) => (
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
      <p className="small muted">
        The cards are the published 2026 calendar, written into the app. The line above them is the
        live session list from OpenF1, which is the one that knows what is happening today.
      </p>
    </section>
  )
}

// Home page: workflow cards + the live panel
export default function Overview() {
  return <div className="stack home-stack">
    <section className="home-intro"><h1>Choose a workflow</h1><p>Forecast before a race, replay every lap, or explore with the race agent.</p></section>
    <section className="feature-grid" aria-label="WhyLap workflows">{FEATURES.map((feature) => <Link className="feature-card" to={feature.to} key={feature.title}><div className="feature-card-top"><span>{feature.number} <i aria-hidden="true">{feature.icon}</i></span>{feature.badge && <em>{feature.badge}</em>}</div><h2>{feature.title}</h2><p>{feature.text}</p><b>{feature.action} →</b></Link>)}</section>
    <LiveNow />
  </div>
}
