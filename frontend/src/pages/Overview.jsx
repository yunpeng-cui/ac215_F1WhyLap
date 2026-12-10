import { useEffect, useState } from 'react'
import { Link, useNavigate } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { playableRaces } from '../data/playable.js'
import { upcomingRaces, countdown, localTime } from '../data/upcoming.js'
import { preRaceModelLabel } from '../components/PreRaceModels.jsx'
import { modelName } from '../components/ModelSwitch.jsx'
import { useAdvanced } from '../data/mlFamiliarity.js'

// The places to go, as an index rather than a grid of equal tiles: the order is the order a race
// weekend runs in, and the agent - the thing the rest leads to - is the one set in signal colour.
const DESTINATIONS = [
  { to: '/replay', title: 'Race Replay', text: 'Watch a finished race lap by lap, with the reasons behind every swing.' },
  { to: '/live', title: 'Live', text: 'Follow a session as it runs.' },
  { to: '/pre-race', title: 'Pre-Race', text: 'The forecast before lights out, and why the favourites are favourites.' },
  { to: '/agent', title: 'Race Agent', text: 'Ask about any race, driver or lap in plain words.', agent: true },
  { to: '/settings', title: 'Settings', text: 'Default models, playback speed and the advanced view.' },
]

/**
 * What is on now, from the calendar rather than a constant: `/api/live/status` knows whether a
 * session is running and what is next.
 */
function LiveStatus() {
  const [status, setStatus] = useState(null)
  const [failed, setFailed] = useState(false)
  useEffect(() => {
    const controller = new AbortController()
    api.liveStatus({ signal: controller.signal })
      .then(setStatus)
      .catch((e) => { if (e.name !== 'AbortError') setFailed(true) })
    return () => controller.abort()
  }, [])
  const live = status?.live
  const next = status?.next?.[0]
  return (
    <aside className="home-status" aria-label="Live status">
      <span className="k"><span className={`live-dot${live ? '' : ' idle'}`} aria-hidden="true" />{live ? 'Live now' : 'Live'}</span>
      {/* Circuit first: OpenF1's `name` is the session type alone - "Race", "Practice 1". */}
      <p>
        {!status && !failed ? <span className="muted">Checking the calendar…</span>
          : failed ? <span className="muted">The calendar could not be reached.</span>
            : live ? <><b>{live.circuit} {live.name}</b> is running now.</>
              : next ? <>Next: <b>{next.circuit} {next.name}</b>, {localTime(next.startsAt)} — in {countdown(next.secondsUntilStart)}.</>
                : <span className="muted">No session is scheduled. Replays are always available.</span>}
      </p>
      <div className="row-actions">
        <Link className="btn primary" to={live ? '/live' : '/replay'}>{live ? 'Watch live' : 'Watch a replay'}</Link>
        {live ? null : <Link className="btn" to="/live">Open Live</Link>}
      </div>
    </aside>
  )
}

const share = (part, whole) => `${Math.round(part * whole)}`

/**
 * The season in two numbers, as the published evaluation scored it - nothing here is typed in.
 * The pre-race figure is the season average in the per-race score export for the default model;
 * the in-race one is the `by_season` block of the in-race model's held-out test metrics.
 * Both are expanding-window: every race in the season was forecast by a model fitted only on the
 * races before it, so none of these numbers saw the result it is scored against.
 *
 * If either source is missing, that half is left out rather than filled with a stand-in.
 */
function SeasonNumbers() {
  const { races, preRaceModels = [], inRaceModelId } = useApp()
  const [advanced] = useAdvanced()
  const [pre, setPre] = useState(null)
  const [inRace, setInRace] = useState(null)
  const [state, setState] = useState('loading')

  const preModel = preRaceModels.find((m) => m.default) || preRaceModels[0]
  // The newest season with pre-race forecasts, and its latest race - whose score export carries
  // the average over every scored race of that season.
  const scored = races.filter((r) => r.capabilities?.preRace)
  const season = scored.length ? Math.max(...scored.map((r) => r.season)) : null
  const anchor = scored.filter((r) => r.season === season).sort((a, b) => b.round - a.round)[0]

  useEffect(() => {
    if (!anchor || !preModel || !inRaceModelId) return undefined
    const controller = new AbortController()
    const { signal } = controller
    Promise.allSettled([
      api.preraceScores(anchor.raceId, { signal }),
      api.evaluation('inRace', inRaceModelId, 'test', { signal }),
    ]).then(([scores, evaluation]) => {
      if (signal.aborted) return
      const avg = scores.status === 'fulfilled' ? scores.value.seasonAverage : null
      const mine = avg?.[preModel.id]
      setPre(mine ? { mine } : null)
      const bySeason = evaluation.status === 'fulfilled' ? evaluation.value.metrics?.by_season : null
      const row = bySeason?.[String(season)]
      setInRace(row ? { row } : null)
      setState(mine || row ? 'ready' : 'empty')
    })
    return () => controller.abort()
  }, [anchor?.raceId, preModel?.id, inRaceModelId, season]) // eslint-disable-line react-hooks/exhaustive-deps

  if (state === 'empty') return null
  if (state === 'loading') {
    return (
      <section className="home-numbers loading" aria-busy="true" aria-label="Season results loading">
        <span className="spinner" aria-hidden="true" /> Scoring the season…
      </section>
    )
  }

  // One figure each, and the same question both times: how often did the model's favourite
  // actually win? It needs no reference point to read. (The calibration gap was left out on
  // purpose: it is flattered by thousands of near-zero predictions for cars that were never in
  // contention, which are trivially right.)
  const figures = []
  if (pre) {
    const { mine } = pre
    figures.push({
      key: 'pre',
      stage: 'Before the race',
      big: share(mine.top_pick_won, mine.races),
      unit: `/${mine.races}`,
      label: 'races won by our pre-race favourite',
      model: preRaceModelLabel(preModel, advanced),
    })
  }
  if (inRace?.row.winner_top_pick) {
    const r = inRace.row
    figures.push({
      key: 'in',
      stage: 'During the race',
      big: `${Math.round(r.winner_top_pick.model * 100)}%`,
      unit: null,
      label: 'of race laps, our favourite at that moment went on to win',
      model: modelName(inRaceModelId),
      detail: `${Number(r.rows).toLocaleString('en-US')} driver-lap predictions`,
    })
  }
  if (!figures.length) return null

  return (
    <section className="home-numbers" aria-labelledby="home-numbers-title">
      <h2 id="home-numbers-title">{season} season</h2>
      {figures.map((f) => (
        <div key={f.key} className="home-figure">
          <b>{f.big}{f.unit && <em>{f.unit}</em>}</b>
          <span>
            <i>{f.stage}</i>
            {f.label}
            <small title={f.detail}>{f.model} model</small>
          </span>
        </div>
      ))}
      <p className="home-numbers-note">
        Every race forecast by a model trained only on the races before it.{' '}
        <Link to="/evaluation">How it’s measured →</Link>
      </p>
    </section>
  )
}

export default function Overview() {
  const { changeRace } = useApp()
  const navigate = useNavigate()
  const upcoming = upcomingRaces()
  // The latest races the replay can actually play, newest first.
  const [recent, setRecent] = useState([])
  useEffect(() => {
    const controller = new AbortController()
    playableRaces({ signal: controller.signal })
      .then(({ races }) => setRecent(races.slice().sort((a, b) => b.season - a.season || b.round - a.round).slice(0, 9)))
      .catch(() => {})
    return () => controller.abort()
  }, [])

  return <div className="home">
    <section className="home-hero">
      <h1>Who’s winning,<br />and <em>why</em>,<br />every lap.</h1>
      <div>
        <p className="home-lede">
          WhyLap puts a probability on every car after every lap, and shows the model’s own reasons each
          time the number moves — then lets you ask about it.
        </p>
        <LiveStatus />
      </div>
    </section>

    <SeasonNumbers />

    <section className="home-section" aria-labelledby="home-go">
      <h2 id="home-go">What would you like to do?</h2>
      <ol className="home-index">
        {DESTINATIONS.map((d, i) => (
          <li key={d.to} className={d.agent ? 'agent' : ''}>
            <Link to={d.to}>
              <span className="n">0{i + 1}</span>
              <span className="t">{d.title}</span>
              <span className="d">{d.text}</span>
              <span className="go" aria-hidden="true">→</span>
            </Link>
          </li>
        ))}
      </ol>
    </section>

    {recent.length > 0 && (
      <section className="home-section" aria-labelledby="home-recent">
        <h2 id="home-recent">Replay a recent race</h2>
        <ul className="home-races">
          {recent.map((r) => (
            <li key={r.raceId}>
              <button type="button" onClick={() => { changeRace(r.raceId); navigate('/replay') }}>
                <span className="yr">{r.season} R{r.round}</span>
                <b>{r.name}</b>
                <span className="go">{r.capabilities?.explanations ? 'with reasons' : 'replay'} →</span>
              </button>
            </li>
          ))}
        </ul>
      </section>
    )}

    {upcoming.length > 0 && (
      <section className="home-section" aria-labelledby="home-calendar">
        <h2 id="home-calendar">Still to come this season</h2>
        <div className="race-carousel" aria-label="Upcoming races" title="2026 season calendar">
          {upcoming.map((race) => (
            <article className="upcoming-card" key={race.round} aria-label={`Round ${race.round}, ${race.name}, ${race.dates}`}>
              <div className="upcoming-art">
                <span>{race.code}</span>
                <div className="upcoming-overlay"><b>{race.name}</b><small>R{race.round} · {race.dates}</small></div>
              </div>
            </article>
          ))}
        </div>
      </section>
    )}
  </div>
}
