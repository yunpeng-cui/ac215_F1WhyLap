import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { api } from '../data/api.js'
import { AdvancedToggle, Card, Loading, Notice, teamColor } from '../components/ui.jsx'
import TimingTower from '../components/TimingTower.jsx'
import TrackMap from '../components/TrackMap.jsx'
import FieldTower from '../components/FieldTower.jsx'
import DriverCard from '../components/DriverCard.jsx'
import ProbabilityChart from '../components/ProbabilityChart.jsx'
import ModelSwitch, { modelName } from '../components/ModelSwitch.jsx'
import { useAdvanced } from '../data/mlFamiliarity.js'
import Explanations from '../components/Explanations.jsx'
import RaceCommentary from '../components/RaceCommentary.jsx'
import RaceChat from '../components/RaceChat.jsx'
import { ProgressBuffer } from '../data/replay.js'
import { countdown, localTime } from '../data/upcoming.js'
import QualifyingResult from '../components/QualifyingResult.jsx'

// How often each thing is asked for. Named rather than inline because the page states them: a
// viewer watching cars move at 60 Hz deserves to know the model underneath speaks once a lap.
const STATUS_EVERY_MS = 60_000
const SNAPSHOT_EVERY_MS = 10_000
const TRACK_EVERY_MS = 8_000
const HISTORY_EVERY_MS = 20_000
// How far behind the newest sample the playhead runs. Positions arrive in bursts - the collector
// pulls a window every 15 s and this page picks it up every 8 s - so a playhead pinned to the
// newest sample jumps and then sits still. Keep more than one collector-plus-poll cycle buffered:
// the previous six-second margin was exhausted well before the next batch arrived, which made
// every healthy live session visibly freeze between updates.
const FOLLOW_LAG_S = 30
// Cars drawn on the probability chart. Beyond about five the lines stop being distinguishable
// by team colour, and the ones below fifth place are all flat against the axis anyway.
const CHART_CARS = 5
// Team colours come from the track manifest's driver list, so a circuit with no track artifact
// has none - and the runbook says that is an ordinary outcome, not a failure. Without a fallback
// the chart would then draw five identical grey curves and the legend would be the only way to
// tell the cars apart.
const FALLBACK_COLOURS = ['#e8453c', '#2f6fde', '#f0a202', '#1f9d61', '#9b5de5', '#00a7b5']

/**
 * How fast the page is actually running, measured rather than claimed.
 *
 * It owns its own loop and its own second-by-second state so that reading it does not re-render
 * the track, the tower or the chart. The numbers are worth showing because the page runs at four
 * different speeds at once, and a viewer who is told only "live" will reasonably assume the
 * model is re-deciding sixty times a second. It is not: it speaks once a lap.
 */
function LiveCadence({ bufferRef, nowRef }) {
  const [reading, setReading] = useState({ fps: 0, behind: 0 })
  const frames = useRef(0)

  useEffect(() => {
    let raf = 0
    const count = () => { frames.current += 1; raf = requestAnimationFrame(count) }
    raf = requestAnimationFrame(count)
    const id = setInterval(() => {
      const buffer = bufferRef.current
      setReading({
        fps: frames.current,
        behind: buffer && buffer.loaded > 0 ? Math.max(0, buffer.loadedS - nowRef.current) : 0,
      })
      frames.current = 0
    }, 1000)
    return () => { cancelAnimationFrame(raf); clearInterval(id) }
  }, [bufferRef, nowRef])

  return (
    <p className="small muted cadence">
      <b>Refresh rates.</b>{' '}
      Cars <b>{reading.fps || '—'} fps</b> (interpolated between 4 Hz samples) ·
      positions fetched every {TRACK_EVERY_MS / 1000}s ·
      probabilities every {SNAPSHOT_EVERY_MS / 1000}s ·
      the chart every {HISTORY_EVERY_MS / 1000}s ·
      calendar every {STATUS_EVERY_MS / 1000}s.
      {' '}The model itself produces one number per car <b>per completed lap</b> — roughly every
      80–100 seconds — so the curve genuinely has nothing to say in between. The animation is
      smooth because positions are measured four times a second, not because the prediction is.
      {reading.behind > 0 && <> Showing <b>{reading.behind.toFixed(0)}s</b> behind the newest
        position received.</>}
    </p>
  )
}

/**
 * Where a race weekend starts from.
 *
 * Separate from the replay because live and replay are different acts: a replay is a timeline you
 * scrub, a live session is one moment you follow. What they share is the track, the running order
 * and the model, so the live view reuses the replay's components rather than its controls.
 *
 * It is also the honest place to say what is and is not connected. A session being live on
 * OpenF1's calendar is not the same as our collector recording it, and the page distinguishes the
 * two rather than implying the pipeline is running.
 */
export default function Live() {
  const [advanced] = useAdvanced()
  const [status, setStatus] = useState(null)
  const [snapshot, setSnapshot] = useState(null)
  const [selected, setSelected] = useState('')
  const [error, setError] = useState('')
  const [track, setTrack] = useState(null)
  // Kept apart from `track` on purpose: this is the one thing about the track that changes while
  // a session runs, and folding it back into the manifest object would churn it on every poll.
  const [samples, setSamples] = useState(0)
  const [order, setOrder] = useState([])
  const [history, setHistory] = useState(null)
  const [hovered, setHovered] = useState(null)
  const [metric, setMetric] = useState('win')
  // Which model is highlighted, and whether the chart is comparing cars or comparing models.
  // Neither changes what runs: every tick scores all three, and all three are always drawn.
  const [activeModel, setActiveModel] = useState('')
  const [byModel, setByModel] = useState(false)
  const [drawer, setDrawer] = useState(null)
  const chatInput = useRef(null)
  const buffer = useRef(null)
  // The first progress request fills the buffer from the start of the race. Do not let the
  // animation consume those partial chunks: it would race from lights-out at up to 60x before
  // the request can place the playhead at the live edge, then appear to freeze when it catches up.
  const playheadReady = useRef(false)
  // Live playback has no scrubber: the playhead follows the newest sample that has arrived. It
  // is advanced by its own clock rather than set from each fetch - see the effect below.
  const nowRef = useRef(0)

  // Escape closes the timing drawer, as it does on the replay.
  useEffect(() => {
    if (!drawer) return undefined
    const onKey = (event) => { if (event.key === 'Escape') setDrawer(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [drawer])

  useEffect(() => {
    let cancelled = false
    const load = () => api.liveStatus()
      .then((value) => { if (!cancelled) { setStatus(value); setError('') } })
      // Kept beside the last good answer rather than instead of it - see the render below.
      .catch((e) => { if (!cancelled) setError(e.message) })
    load()
    // The answer only changes when a session starts or ends.
    const id = setInterval(load, STATUS_EVERY_MS)
    return () => { cancelled = true; clearInterval(id) }
  }, [])

  // The snapshot only changes when a lap completes, so this is a slow poll, not a stream.
  // It is fetched whether or not the collector is still ticking: a stale snapshot marked as
  // stale is more use than an empty page, and hiding it would also hide that it went stale.
  //
  // One failed poll is not the session ending. Dropping the snapshot on the first error took the
  // whole dashboard off the page for ten seconds, the page shrank to a card or two, and the
  // browser put the viewer back at the top - so a transient miss while the collector was
  // replacing the file read as the page "refreshing" and throwing them out of where they were.
  // What is on screen is kept until the snapshot has been missing three polls running.
  useEffect(() => {
    let cancelled = false
    let misses = 0
    const load = () => api.liveSnapshot()
      .then((value) => { if (!cancelled) { misses = 0; setSnapshot(value) } })
      .catch(() => { misses += 1; if (!cancelled && misses >= 3) setSnapshot(null) })
    load()
    const id = setInterval(load, SNAPSHOT_EVERY_MS)
    return () => { cancelled = true; clearInterval(id) }
  }, [status?.collector?.connected, status?.collector?.updatedAt])

  // The probability curve. Polled on its own, slower rhythm: it is twenty times the size of a
  // snapshot and only grows when a lap settles, so there is nothing to gain from asking often.
  // A different session starts from an empty chart; a failed poll of the same one does not.
  useEffect(() => { setHistory(null) }, [snapshot?.sessionKey])
  useEffect(() => {
    if (!snapshot) { setHistory(null); return undefined }
    let cancelled = false
    const load = () => api.liveHistory()
      .then((value) => { if (!cancelled) setHistory(value) })
      // A 404 is ordinary before the whole field has completed a lap, and then there is nothing
      // to clear. After that a failure is a missed poll, and blanking the chart for it would
      // make the card jump in height under the reader.
      .catch(() => {})
    load()
    const id = setInterval(load, HISTORY_EVERY_MS)
    return () => { cancelled = true; clearInterval(id) }
  }, [snapshot?.sessionKey, snapshot?.lap])

  // The geometry, fetched once per session. None of it changes while a session runs - the centre
  // line is a thousand fixed points - so this object is never replaced on a timer. Replacing it
  // re-ran the track layer's projection of all 1,070 points and tore down and restarted the
  // animation loop, every eight seconds, which is what the cars were hitching on.
  useEffect(() => {
    if (!snapshot?.sessionKey) {
      setTrack(null)
      buffer.current = null
      playheadReady.current = false
      nowRef.current = 0
      return undefined
    }
    let cancelled = false
    api.liveTrack()
      .then((value) => {
        if (cancelled) return
        buffer.current = new ProgressBuffer(null, value)
        playheadReady.current = false
        nowRef.current = 0
        setTrack(value)
        setSamples(value.samples)
      })
      .catch((e) => {
        // A session with no track artifact is normal; anything else is worth seeing.
        if (cancelled) return
        if (e?.status !== 404) console.error('live track failed', e)
        setTrack(null)
        buffer.current = null
      })
    return () => { cancelled = true }
  }, [snapshot?.sessionKey])

  // How much of it has been written. A few bytes on a timer rather than the whole manifest; the
  // buffer is extended rather than rebuilt, so nothing already fetched is fetched again.
  useEffect(() => {
    if (!track) return undefined
    let cancelled = false
    const load = () => api.liveTrackHead()
      .then((head) => {
        if (cancelled || !buffer.current) return undefined
        buffer.current.extend(head.samples)
        buffer.current.limit = head.samples
        setSamples(head.samples)
        return buffer.current.ensure(head.samples / head.sampleHz, 0, 300)
      })
      .then(() => {
        if (cancelled || !buffer.current) return
        // Seed the playhead, and re-seed only if it has fallen hopelessly behind - a page left
        // open through an outage should not play its way back minute by minute. The threshold is
        // far past anything the clock below cannot close on its own, so the two do not fight.
        const edge = Math.max(0, buffer.current.loadedS - FOLLOW_LAG_S)
        if (!playheadReady.current || edge - nowRef.current > 900) nowRef.current = edge
        playheadReady.current = true
      })
      .catch(() => { /* the session ending mid-poll is ordinary */ })
    load()
    const id = setInterval(load, TRACK_EVERY_MS)
    return () => { cancelled = true; clearInterval(id) }
  }, [track])

  // The playhead's own clock.
  //
  // Positions arrive in bursts - a window every 15 s from the collector, picked up every 8 s by
  // this page - so setting the playhead from each fetch moved every car a long way about eight
  // times a minute and froze them in between. Running a clock instead means the track map
  // interpolates between two real 4 Hz samples on every frame, which is what makes the motion
  // continuous. Nothing is invented: the playhead is hard-clamped to what has actually arrived,
  // so when the data stops the cars stop with it rather than coasting on a guess.
  useEffect(() => {
    let raf = 0
    let previous = performance.now()
    // The playhead's speed is itself eased. A batch landing moves the live edge in one step, so
    // the speed *needed* to follow it jumps too - and a speed that jumps is as visible as a
    // position that jumps, just as a lurch instead of a teleport.
    let rate = 1
    const step = (stamp) => {
      // Clamped: a backgrounded tab resumes with a huge delta, which would otherwise teleport
      // the field forward in a single frame.
      const elapsed = Math.min(0.25, (stamp - previous) / 1000)
      previous = stamp
      const current = buffer.current
      if (playheadReady.current && current && current.loaded > 0) {
        const behind = (current.loadedS - FOLLOW_LAG_S) - nowRef.current
        // Proportional, not a jump: at the live edge it runs at real speed, and the further
        // behind it has fallen the faster it closes - so a gap is covered by a second or two of
        // quick motion rather than a teleport. Following a real session it sits at about 1x,
        // since positions arrive roughly as fast as they are consumed. A rehearsal at 45x is
        // the extreme case: data lands in ten-minute bursts, and this settles into running
        // them off at 45x rather than snapping forward once every tick.
        const target = Math.max(0.5, Math.min(60, 1 + behind / 8))
        // Ease toward it over about half a second, so the field accelerates rather than lurches.
        rate += (target - rate) * Math.min(1, elapsed * 2)
        // Never past what has arrived, and never backwards: a car stepping back down the road
        // reads as a crash.
        nowRef.current = Math.min(current.loadedS, nowRef.current + elapsed * rate)
      }
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [])

  const selectByCar = useCallback((car) => {
    const row = snapshot?.drivers.find((d) => d.code === car.code)
    if (row) setSelected(row.driverId)
  }, [snapshot])

  const selectedNumber = track && snapshot
    ? track.drivers.find((d) => d.code === snapshot.drivers.find((x) => x.driverId === selected)?.code)?.driverNumber
    : null

  // Which models the collector is actually publishing. The page never assumes the three it was
  // built for: an artifact fitted before they existed serves one model, and labelling a logistic
  // regression's number "LightGBM" is the kind of error nothing downstream could ever catch.
  // Joined to a string first so that a fresh poll of identical ids does not churn the chart.
  const modelKey = (snapshot?.models || []).join(',')
  const podiumKey = (snapshot?.podiumModels || []).join(',')
  const models = useMemo(() => (modelKey ? modelKey.split(',') : []), [modelKey])
  const podiumModels = useMemo(() => (podiumKey ? podiumKey.split(',') : []), [podiumKey])
  // Win and podium do not have to come from the same set: a model that can rank a winner is not
  // automatically one that was fitted to rank a podium, and the payload says which did.
  const metricModels = metric === 'win' ? models : podiumModels

  useEffect(() => {
    if (models.length && !models.includes(activeModel)) setActiveModel(snapshot?.primaryModel || models[0])
  }, [models, activeModel, snapshot?.primaryModel])

  // Who the chart draws: whoever the highlighted model currently rates highest, plus the selected
  // driver even when they are nowhere near the front - picking a car and then not finding it on
  // the chart is worse than a sixth line.
  const series = useMemo(() => {
    if (!history?.drivers?.length) return []
    const colours = new Map((track?.drivers || []).map((d) => [d.code, d.colour]))
    const now = new Map((snapshot?.drivers || []).map((d) => [
      d.driverId, d.winProbabilityBy?.[activeModel] ?? d.winProbability ?? 0,
    ]))
    const ranked = [...history.drivers].sort((a, b) => (now.get(b.driverId) ?? 0) - (now.get(a.driverId) ?? 0))
    const shown = ranked.slice(0, CHART_CARS)
    if (selected && !shown.some((d) => d.driverId === selected)) {
      const extra = ranked.find((d) => d.driverId === selected)
      if (extra) shown.push(extra)
    }
    return shown.map((d, i) => ({ ...d, colour: colours.get(d.code) || FALLBACK_COLOURS[i % FALLBACK_COLOURS.length] }))
  }, [history, snapshot, track, selected, activeModel])

  // Comparing models means comparing them on one car, so the by-model view narrows to a single
  // line's worth of cars: the selected one, or failing that the one the models are explaining.
  // It only applies where there is more than one model to compare - switching to a metric that
  // only one model produces has to fall back to the ordinary view rather than silently showing
  // one car and calling it a comparison.
  // Comparing models is part of the advanced view; the plain view draws one line per car.
  const compare = advanced && byModel && metricModels.length > 1
  const chartModels = useMemo(() => {
    if (advanced) return metricModels
    return metricModels.includes(activeModel) ? [activeModel] : metricModels.slice(0, 1)
  }, [advanced, metricModels, activeModel])
  const focusId = selected || snapshot?.explainedDriver || ''
  const chartSeries = useMemo(() => {
    if (!compare) return series
    const one = series.find((d) => d.driverId === focusId)
    return one ? [one] : series.slice(0, 1)
  }, [compare, series, focusId])

  // Hover wins over selection: the pointer is a question being asked right now.
  const shownDriver = hovered
    || (track && selectedNumber ? track.drivers.find((d) => d.driverNumber === selectedNumber) : null)
  const shownRow = snapshot?.drivers.find((d) => d.code === shownDriver?.code) || null
  const shownOrder = order.find((c) => c.driverNumber === shownDriver?.driverNumber) || null
  const leaderOnTrack = order[0] || null

  // An error only takes the page when there is nothing else to show. Once the calendar has
  // loaded, a failed refresh keeps the last answer on screen instead of replacing the page.
  if (error && !status) return <div className="stack"><Notice kind="error">{error}</Notice></div>
  if (!status) return <Loading label="Loading…" />

  const { live, next, collector } = status
  // A practice session is not what any of this was fitted for. `GapToLeader`, `RaceProgress` and
  // `LapsRemaining` are race quantities, and a practice session has no finishing order for a
  // "win probability" to be about at all. Running the pipeline against one is a worthwhile test
  // of the plumbing; the numbers it puts on screen are not a prediction of anything, and a
  // screenshot of them would otherwise travel without that attached.
  const practice = Boolean(live) && !/race|sprint/i.test(live.name || '')
  // Whether what is on screen is the session that is on the calendar. They come apart more often
  // than you would think: a rehearsal's snapshot stays on disk, so during a real session the page
  // can be showing a finished race from a different weekend. Any sentence about "these numbers"
  // has to check this first, or it labels one session's figures with another session's caveat.
  const showingLive = Boolean(live && snapshot && String(snapshot.sessionKey) === String(live.sessionKey))
  // The session this page is about: the one running, or the one it is waiting for. Both the
  // countdown and the qualifying order are asked for by this key, so they can never end up
  // describing two different races. Written as "<circuit> <name>" wherever it is shown, because
  // OpenF1's `name` is the session type alone - "Race", "Practice 1" - and on its own says
  // nothing about which weekend is meant.
  const upNext = live || next?.[0] || null

  // The session summary: running, waiting, or nothing on the calendar. Shown as the page itself
  // when there is no snapshot, and under the workspace when there is.
  const sessionCard = live ? (
    <Card title={live.meeting || live.circuit}>
      <div className="live-now">
        <div>
          <div className="live-name">{live.name}</div>
          <div className="small muted">
            {live.circuit}{live.country ? ` · ${live.country}` : ''} · until {localTime(live.endsAt)}
          </div>
        </div>
        <span className="live-dot" aria-hidden="true" />
      </div>
      {collector?.connected ? (
        advanced && <Notice><b>Collecting.</b> Lap {collector.lap} of {collector.totalLaps}.</Notice>
      ) : collector?.collecting ? (
        // The collector is running and has nothing to show yet. Saying "not recording" here was
        // wrong for the whole of Mexico FP3, where OpenF1 published no laps at all.
        advanced ? (
          <Notice>
            <b>Collecting {collector.collecting.eventName || `session ${collector.collecting.sessionKey}`}.</b>{' '}
            Nothing can be scored yet: {collector.collecting.reason}. The models need a completed
            timed lap; until one exists there is nothing to put on the page. So far this session
            has produced{' '}
            {collector.collecting.rows?.laps ?? 0} lap rows and{' '}
            {collector.collecting.rows?.position ?? 0} position rows.
            {' '}Last checked {new Date(collector.collecting.updatedAt).toLocaleTimeString()}.
          </Notice>
        ) : <Notice>Waiting for the first timed lap.</Notice>
      ) : advanced ? (
        <Notice kind="warning">
          <b>A session is running, but the cloud collector has not published a current
          snapshot.</b> Check the <code className="live-cmd">whylap-live-runner</code> Cloud Run
          Job. Until it starts producing data this page only knows the calendar.
        </Notice>
      ) : <Notice kind="warning">Live data isn’t available yet.</Notice>}
    </Card>
  ) : (
    <Card title={upNext ? `Next: ${upNext.circuit} ${upNext.name}` : 'Nothing running right now'}>
      {upNext
        ? <p className="live-next"><b>{localTime(upNext.startsAt)}</b> — in {countdown(upNext.secondsUntilStart)}</p>
        : <p className="live-next muted">No session is on the calendar. A finished race can be watched lap by lap in the replay.</p>}
      <div className="row-actions">
        <Link className="btn primary" to="/replay">Watch a replay</Link>
      </div>
    </Card>
  )

  const sessionsCard = (
    <Card title="Next sessions" info="Times are shown in your timezone."
      right={advanced ? <span className="small muted">from OpenF1</span> : null}>
      {!next?.length ? <div className="empty">No upcoming sessions.</div> : (
        <ul className="session-list">
          {next.map((session) => (
            <li key={session.sessionKey}>
              <span className="sl-when">{localTime(session.startsAt)}</span>
              <span className="sl-name">{session.name}</span>
              <span className="sl-where small muted">{session.circuit}</span>
              <span className="sl-in">in {countdown(session.secondsUntilStart)}</span>
            </li>
          ))}
        </ul>
      )}
      {advanced && (
        <p className="small muted live-note">
          A session counts as live from 30 minutes before it starts until 30 minutes after it ends,
          which is the window OpenF1 serves.
        </p>
      )}
    </Card>
  )

  const statusPill = <span className={`pill pill-status${live ? ' on-air' : ''}`}>{live ? 'Live now' : 'No session'}</span>

  // Nothing collected: the page is the calendar.
  if (!snapshot) {
    return <div className="stack live-page">
      <div className="page-head">
        <h1>Live</h1>
        <div className="head-tools">{statusPill}<AdvancedToggle /></div>
      </div>
      <div className="grid-2">
        {sessionCard}
        {upNext ? <QualifyingResult sessionKey={upNext.sessionKey} /> : sessionsCard}
      </div>
      {upNext && sessionsCard}
    </div>
  }

  // ---------- a snapshot exists: the race workspace ----------

  const activeValue = (d) => d.winProbabilityBy?.[activeModel] ?? d.winProbability
  // The change over the last settled lap, from the curve's own last two points.
  const previous = new Map((history?.drivers || []).map((d) => {
    const values = d.winBy?.[activeModel] || d.win || []
    return [d.driverId, values.length > 1 ? values.at(-1) - values.at(-2) : null]
  }))
  const towerRows = snapshot.drivers.slice().sort((a, b) => (a.position ?? 99) - (b.position ?? 99)).map((d) => ({
    driverId: d.driverId,
    code: d.code,
    team: d.team,
    colour: (track?.drivers || []).find((t) => t.code === d.code)?.colour || teamColor(d.team),
    position: d.position,
    gapToLeader: d.gapToLeader ?? null,
    compound: d.compound,
    tyreLife: d.tyreLife,
    winProbability: activeValue(d) ?? null,
    winDelta: previous.get(d.driverId) ?? null,
  }))
  const mover = towerRows.reduce((best, r) => (r.winDelta != null && Math.abs(r.winDelta) > Math.abs(best?.winDelta ?? 0) ? r : best), null)
  const leaderRow = towerRows[0]
  const secondRow = towerRows[1]
  const explainedCode = snapshot.drivers.find((d) => d.driverId === snapshot.explainedDriver)?.code

  return <>
    <div className="ws live-page">
      <section className="ws-status" aria-label="Session status">
        <div className="ws-title">
          <h1>Live</h1>
          <span className="ws-event">{snapshot.eventName || `Session ${snapshot.sessionKey}`}</span>
        </div>
        <div className="ws-lap">
          <span className="k">Lap</span><span className="ws-lapnum">{snapshot.lap}</span><span className="ws-lapof">/{snapshot.totalLaps}</span>
        </div>
        {leaderRow && (
          <div className="ws-leader">
            <span className="k">Leader</span>
            <span className="ws-code" style={{ '--team': leaderRow.colour }}>{leaderRow.code}</span>
            <span className="ws-sub">{secondRow?.gapToLeader != null ? `+${Number(secondRow.gapToLeader).toFixed(1)}s to ${secondRow.code}` : ''}</span>
          </div>
        )}
        <div className="head-tools">
          {statusPill}
          {/* The calendar and the collector are different claims. A snapshot that is not the
              session on the calendar came from a rehearsal, and is labelled as one. */}
          {!showingLive && (
            <span className="pill rehearsal" title="A recorded run, not the session on the calendar">
              {advanced ? 'Rehearsal' : 'Earlier session'}
            </span>
          )}
          {!snapshot.fresh && <span className="pill stale">Not updating</span>}
          <span className="small muted">updated {new Date(snapshot.updatedAt).toLocaleString()}</span>
        </div>
        <button className="btn ws-ask" type="button" onClick={() => chatInput.current?.focus()}>
          <span className="nav-agent-dot" aria-hidden="true" />Ask the agent
        </button>
      </section>

      <div className="ws-notices">
        {live && !showingLive && (
          <Notice><b>{live.circuit} {live.name}</b> is on now; the race below is {advanced ? 'a rehearsal recording' : 'an earlier session'}.</Notice>
        )}
        {advanced && snapshot.degraded && (
          <Notice kind="warning">
            <b>Running on one model, not three.</b>{' '}
            {snapshot.degradedReason || 'The three-model bundle is not loaded.'}{' '}
            Everything on this page still comes from a real model and a real feed — but the model switch and
            the side-by-side explanations are not available, and the single curve is{' '}
            <b>{modelName(snapshot.primaryModel || models[0])}</b>.
            Run <code className="live-cmd">live_runner.py fit</code> to build the bundle.
          </Notice>
        )}
        {practice && showingLive && (advanced ? (
          <Notice kind="warning">
            <b>This is {live.name}, and these numbers are a pipeline test — not a prediction.</b>{' '}
            The models are fitted on races. Three of their inputs — gap to the leader, how far through the race
            it is, and how many laps remain — have no meaning in a practice session, and a practice session has
            no finishing order for a win probability to be about.
            {' '}<b>Two of the inputs are not just meaningless but invented.</b> A practice session has no
            starting grid and no scheduled lap count; the grid and the <b>{snapshot.totalLaps}</b>-lap total
            were supplied by hand when the entry list was built. What is being checked here is that the
            collector, the features, all {models.length || 1} models and the page work end to end against a live feed.
          </Notice>
        ) : (
          <Notice kind="warning">
            <b>{live.name}.</b> The models are built for races, so these numbers are a test, not a prediction.
          </Notice>
        ))}
      </div>

      <div className="ws-grid">
        <aside className="ws-tower" aria-label="The field">
          <FieldTower rows={towerRows} selectedId={selected} onSelect={setSelected} moverId={mover?.driverId}
            lap={snapshot.lap}
            note={`Each car at its own latest completed lap. Δ is the change over the last settled lap${models.length > 1 ? `, by ${modelName(activeModel)}` : ''}.`} />
        </aside>

        <section className="ws-centre" aria-label="Probability and explanation">
          <div className="ws-head">
            <h2>{metric === 'win' ? 'Win' : 'Podium'} probability</h2>
            <div className="seg small" role="group" aria-label="Select probability chart">
              <button className={metric === 'win' ? 'on' : ''} aria-pressed={metric === 'win'} onClick={() => setMetric('win')}>Win</button>
              <button className={metric === 'podium' ? 'on' : ''} aria-pressed={metric === 'podium'} onClick={() => setMetric('podium')}>Podium</button>
            </div>
            {metricModels.length > 1 && <ModelSwitch models={metricModels} active={activeModel} onSelect={setActiveModel} />}
            {advanced && metricModels.length > 1 && (
              <button className={`btn ghost small${byModel ? ' on' : ''}`} onClick={() => setByModel((on) => !on)} disabled={!chartSeries.length}>
                {byModel ? 'Compare cars' : 'Compare models'}
              </button>
            )}
          </div>
          <div className="ws-chart">
            <ProbabilityChart
              series={chartSeries}
              metric={metric}
              models={chartModels}
              activeModel={activeModel}
              byModel={compare}
              totalLaps={snapshot.totalLaps}
              throughLap={history?.settledThroughLap || 0}
              selectedId={selected}
              onSelect={setSelected}
            />
            {advanced && (
              <p className="small muted track-caption" style={{ padding: '0 12px' }}>
                {compare
                  ? <><b>{chartSeries[0]?.code || '—'}</b>, scored by all {metricModels.length} models: where the lines separate, the models disagree about this car by that much. </>
                  : <>The leading cars by <b>{modelName(activeModel)}</b>, plus whoever is selected; the other models faint. </>}
                {metric === 'podium' && models.length > 1 && podiumModels.length <= 1 && <><b>Podium comes from one model only.</b> </>}
                Each step is one completed lap.
                {history?.settledThroughLap > 0 && history.settledThroughLap < snapshot.lap && (
                  <> The curve stops at lap <b>{history.settledThroughLap}</b> while the leader is on lap <b>{snapshot.lap}</b>: a lap is drawn once the whole field has finished it.</>
                )}
              </p>
            )}
          </div>
          <div className="ws-why">
            {metric === 'podium' ? (
              // Deliberately not the win explanation under a different heading: a reader on the
              // podium tab would take it for an explanation of the podium number, and it is not one.
              !advanced ? <Notice>Reasons are shown for win probability only.</Notice> : <Notice>
                <b>Podium probability is not decomposed, and this panel does not fall back to the
                win explanation.</b> The win explanation rests on an identity: within a lap the scores go
                through a softmax, so a car&apos;s probability splits exactly into named parts that add back up.
                The podium number is not built that way, so a split would produce parts that look right and do
                not add up. Switch to <b>Win</b> for the explanations.
              </Notice>
            ) : (
              <Explanations
                explanations={snapshot.explanations}
                models={models}
                active={activeModel}
                driverCode={explainedCode}
                lap={snapshot.explainedLap}
                colour={towerRows.find((r) => r.code === explainedCode)?.colour}
              />
            )}
          </div>
        </section>

        <aside className="ws-rail" aria-label="Track, commentary and the Race Agent">
          {track && buffer.current && (
            <div className="rail-section rail-track">
              <div className="track-head">
                <b>{track.circuit} · on track</b>
                <span className="small muted mono">{advanced ? `${samples} samples` : (snapshot?.drivers?.length || order.length) ? `${snapshot?.drivers?.length || order.length} running` : ''}</span>
              </div>
              <TrackMap manifest={track} bufferRef={buffer} nowRef={nowRef} selectedNumber={selectedNumber}
                onSelect={selectByCar} onOrder={setOrder} pitFlashes={null} onHover={setHovered} compact />
              <DriverCard driver={shownDriver} row={shownRow} position={shownOrder?.position} lap={shownOrder?.lap}
                lapsDown={leaderOnTrack && shownOrder ? Math.max(0, leaderOnTrack.lap - shownOrder.lap) : 0} />
              {advanced && (
                <p className="small muted track-caption">
                  Position along the track is measured; which side a car is drawn on is not. The outline is reused
                  from an earlier race here, since fitting one needs a clean fast lap.
                </p>
              )}
            </div>
          )}
          <div className="rail-section">
            <RaceCommentary snapshot={snapshot} activeModel={activeModel}
              enabled={Boolean(snapshot.fresh)} layout="paged"
              why={snapshot.explanations?.[activeModel]?.plain?.length
                ? { lap: snapshot.explainedLap, driver: explainedCode, lines: snapshot.explanations[activeModel].plain }
                : null} />
          </div>
          <section className="rail-section rail-chat" aria-label="Race Agent">
            <div className="agent-panel-head">
              <span className="agent-glyph" aria-hidden="true">AI</span>
              <b>Ask the Race Agent</b>
              <span>About this session, through lap {snapshot.lap}</span>
            </div>
            <div className="agent-panel-body">
              <RaceChat snapshot={snapshot} activeModel={activeModel} inputRef={chatInput}
                suggestions={explainedCode ? [`Why did ${explainedCode}'s chance change?`, 'Who can still win?', 'What do the tyre strategies look like?'] : []}
                empty="Ask why a number moved, who can still win, or what a strategy means." />
            </div>
          </section>
        </aside>
      </div>

      <footer className="ws-drawers">
        <button type="button" aria-expanded={drawer === 'timing'} onClick={() => setDrawer(drawer === 'timing' ? null : 'timing')}>
          Full timing<span aria-hidden="true">{drawer === 'timing' ? '▾' : '▴'}</span>
        </button>
        <span className="ws-foot"><AdvancedToggle /></span>
        <span className="ws-foot ws-foot-note">Not betting advice</span>
      </footer>

      {drawer === 'timing' && (
        <div className="ws-sheet" role="dialog" aria-label="Full timing">
          <div className="ws-sheet-head">
            <b>Full timing · lap {snapshot.lap}</b>
            <button className="btn small" type="button" onClick={() => setDrawer(null)}>Close ✕</button>
          </div>
          <TimingTower drivers={snapshot.drivers} lap={snapshot.lap} selectedId={selected} onSelect={setSelected} />
          {advanced && (
            <>
              <p className="small muted live-note">
                Each car is shown at its own most recent completed lap, so a lapped car is not dropped from the page.
                Probabilities are normalised within a lap, so across mixed laps they sum to {snapshot.probabilitySum?.toFixed(2)} rather than exactly 1.
                {snapshot.coverage?.drivers > snapshot.drivers.length && (
                  <> <b>Only {snapshot.drivers.length} of {snapshot.coverage.drivers} cars have set a timed lap.</b> The percentages are
                    shares of those {snapshot.drivers.length}, so they will move sharply as the rest arrive.</>
                )}
              </p>
              <LiveCadence bufferRef={buffer} nowRef={nowRef} />
            </>
          )}
        </div>
      )}
    </div>

    <div className="live-pages">
      {sessionCard}
      {upNext ? <QualifyingResult sessionKey={upNext.sessionKey} /> : sessionsCard}
      {upNext && sessionsCard}
    </div>
  </>
}
