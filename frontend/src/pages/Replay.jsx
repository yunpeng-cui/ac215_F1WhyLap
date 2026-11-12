import { memo, useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { ProgressBuffer, clock, lapCrossings } from '../data/replay.js'
import TrackMap from '../components/TrackMap.jsx'
import RunningOrder from '../components/RunningOrder.jsx'
import TimingTower from '../components/TimingTower.jsx'
import DriverCard from '../components/DriverCard.jsx'
import { Card, DriverTag, Loading, Notice, pct } from '../components/ui.jsx'
import { modelColour } from '../components/ProbabilityChart.jsx'
import ModelSwitch, { modelName } from '../components/ModelSwitch.jsx'
import { explainable, useMlFamiliarity } from '../data/mlFamiliarity.js'
import Explanations from '../components/Explanations.jsx'

/**
 * Probability over race time, as a step function - one line per installed model.
 *
 * A model produces one number per completed lap and nothing between, so sloped lines would
 * invent values it never produced. Each step falls where that driver completed a lap.
 *
 * Every model that has a backtest artifact covering this race is drawn, in its own colour, with
 * the selected one thick and filled. The backtest could not separate the three candidates - every
 * paired bootstrap interval contains zero - so showing one and calling it the answer would claim
 * a result the evaluation did not produce. Where the lines diverge is where that tie has
 * consequences, and that is only visible with all of them on the same axes.
 */
function HistoryChartInner({ histories, models, activeModel, metric, lapToTime, nowS, durationS }) {
  const width = 720, height = 230, left = 44, right = 14, top = 14, bottom = 28
  const span = Math.max(durationS, 1)
  const x = (seconds) => left + (Math.min(seconds, span) / span) * (width - left - right)
  const y = (value) => top + (1 - value) * (height - top - bottom)
  const key = metric === 'win' ? 'winProbability' : 'podiumProbability'

  const stepsFor = (rows) => {
    const steps = []
    rows.forEach((item, index) => {
      const from = lapToTime(item.lap)
      const to = index + 1 < rows.length ? lapToTime(rows[index + 1].lap) : Math.min(nowS, span)
      if (from == null || item[key] == null) return
      steps.push(`${x(from)},${y(item[key])}`, `${x(Math.max(to, from))},${y(item[key])}`)
    })
    return steps
  }

  const drawn = (models?.length ? models : [activeModel])
    .map((id) => ({ id, rows: histories?.[id] || [] }))
    .filter((line) => line.rows.length)
    .map((line) => ({ ...line, steps: stepsFor(line.rows), lead: line.id === activeModel }))

  if (!drawn.length) return <div className="empty">Select a driver to load revealed history.</div>

  const active = drawn.find((line) => line.lead) || drawn[0]
  const first = active.rows.find((item) => lapToTime(item.lap) != null)
  const latest = active.rows.at(-1)

  return (
    <svg viewBox={`0 0 ${width} ${height}`} className="chart replay-chart" role="img"
      aria-label={`${metric} probability through ${clock(nowS)}, ${drawn.length} models`}>
      {[0, .25, .5, .75, 1].map((tick) => (
        <g key={tick}>
          <line x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} className="grid" />
          <text x={left - 6} y={y(tick) + 4} textAnchor="end" className="axis">{tick * 100}%</text>
        </g>
      ))}
      {/* The fill belongs to the selected model only. Four translucent areas stacked on each
          other read as one muddy shape rather than as four readings of the same moment. */}
      {active.steps.length > 2 && first && (
        <polygon className="prob-area"
          points={`${x(lapToTime(first.lap))},${y(0)} ${active.steps.join(' ')} ${x(Math.min(nowS, span))},${y(0)}`} />
      )}
      {[...drawn].sort((a, b) => Number(a.lead) - Number(b.lead)).map((line) => (
        <polyline key={line.id} points={line.steps.join(' ')} fill="none"
          className={`prob-step${line.lead ? '' : ' faint'}`}
          style={{ stroke: modelColour(line.id) }} />
      ))}
      <line className="playhead" x1={x(nowS)} x2={x(nowS)} y1={top} y2={height - bottom} />
      {latest?.[key] != null && (
        <circle cx={x(Math.min(nowS, span))} cy={y(latest[key])} r={5}
          className="prob-head" style={{ fill: modelColour(active.id) }} />
      )}
      <text x={width / 2} y={height - 5} textAnchor="middle" className="axis">
        Revealed through {clock(nowS)} · steps at each completed lap
      </text>
    </svg>
  )
}

const HistoryChart = memo(HistoryChartInner)

// NO LONGER ROUTED. /replay now serves SimulatedLive.jsx, which is the merged replay: the same
// live-paced page plus a progress bar that seeks.
//
// Kept for the moment because it carries four things that page does not, and deleting it would
// take them with it silently:
//   * HistoryChart below - one driver, every model, stepped over race *time* rather than laps
//   * the win/podium metric toggle
//   * pit-stop flashes on the track map (the merged page passes pitFlashes={null})
//   * arrow-key seeking and the "Skip the stoppage" button
// Port what is wanted, then delete this file. Do not leave it routed alongside the merged page:
// two replays that disagree about what a race looked like is the thing the merge was for.
export default function Replay() {
  const {
    races, race, raceId, changeRace, inRaceModelId, setInRaceModelId,
    driverId, setDriverId, playbackSpeed, setPlaybackSpeed,
  } = useApp()
  const familiar = useMlFamiliarity()[0] === 'familiar'

  const [models, setModels] = useState([])
  const [manifest, setManifest] = useState(null)
  const [lapManifest, setLapManifest] = useState(null)
  const [snapshot, setSnapshot] = useState(null)
  const [previousSnapshot, setPreviousSnapshot] = useState(null)
  // One revealed history per model, not one for the selected model. All of them are fetched for
  // the same driver and the same lap, so the chart can draw the disagreement rather than making
  // a viewer switch and remember.
  const [histories, setHistories] = useState({})
  const [metric, setMetric] = useState('win')
  const [playing, setPlaying] = useState(false)
  const [mode, setMode] = useState('animated')
  const [error, setError] = useState('')
  const [notCovered, setNotCovered] = useState(false)
  const [loadingTrack, setLoadingTrack] = useState(false)
  const [buffered, setBuffered] = useState(0)
  const [order, setOrder] = useState([])
  const [leaderLap, setLeaderLap] = useState(0)
  const [pitFlashes, setPitFlashes] = useState(new Set())
  const [hovered, setHovered] = useState(null)
  // Only the clock text and the scrubber read this, and it refreshes a few times a second rather
  // than every frame. The cars themselves are moved straight in the DOM by TrackMap.
  const [uiNow, setUiNow] = useState(0)

  const buffer = useRef(null)
  const seekRef = useRef(() => {})
  const redirected = useRef('')
  const nowRef = useRef(0)
  const snapshotCache = useRef(new Map())
  const seenEvents = useRef(new Set())
  const pitTimers = useRef(new Map())

  useEffect(() => { api.models('inRace').then(setModels).catch(() => {}) }, [])

  // The release candidates with an artifact on disk. The logistic baselines are deliberately not
  // here: they were backtested on a different protocol, so a line from one of them on these axes
  // invites a comparison that is not like for like. They remain in the Developer Center.
  // Joined to a string first so that re-fetching the same list does not hand the history effect
  // a new array and set it refetching on a timer.
  const releaseModels = models.filter((m) => m.release)
  const comparableKey = releaseModels.filter((m) => m.available).map((m) => m.id).join(',')
  const comparable = useMemo(() => (comparableKey ? comparableKey.split(',') : []), [comparableKey])

  // Replay is a release-model surface, not the archive of every model ever deployed. Keep only
  // 2024+ races scored by every current candidate. This removes training races and prevents the
  // old v0.2 catalog union from offering a race for which the selected v0.4 model has no rows.
  const [replayRaces, setReplayRaces] = useState([])
  useEffect(() => {
    if (!comparable.length) return undefined
    const controller = new AbortController()
    Promise.all(comparable.map((id) => api.racesForModel(id, { signal: controller.signal })))
      .then((lists) => {
        const shared = lists.reduce(
          (ids, items) => new Set([...ids].filter((id) => items.some((item) => item.raceId === id))),
          new Set(lists[0]?.map((item) => item.raceId) || []),
        )
        setReplayRaces((lists[0] || []).filter((item) => item.season >= 2024 && shared.has(item.raceId)))
      })
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => controller.abort()
  }, [comparable])

  // The app opens on the newest race, which the chosen model may not have been backtested over.
  // Rather than greet the viewer with a warning, move once to the newest race this model can
  // actually replay, preferring one that has track geometry.
  useEffect(() => {
    if (!replayRaces.length) return
    const key = `${inRaceModelId}:${raceId}`
    if (replayRaces.some((item) => item.raceId === raceId) || redirected.current === key) return
    const fallback = replayRaces.find((item) => item.capabilities.track) || replayRaces[0]
    if (!fallback || fallback.raceId === raceId) return
    redirected.current = key
    changeRace(fallback.raceId)
  }, [replayRaces, raceId, inRaceModelId, changeRace])

  // ---------- load a race ----------

  useEffect(() => {
    setPlaying(false); setManifest(null); setLapManifest(null); setSnapshot(null); setPreviousSnapshot(null)
    setHistories({}); setError(''); setNotCovered(false); setOrder([]); setLeaderLap(0)
    setUiNow(0); setBuffered(0); setPitFlashes(new Set())
    nowRef.current = 0
    buffer.current = null
    snapshotCache.current.clear()
    seenEvents.current.clear()
    if (!raceId) return
    const controller = new AbortController()

    api.lapManifest(raceId, inRaceModelId, { signal: controller.signal })
      .then(setLapManifest)
      .catch((e) => {
        if (e.name === 'AbortError') return
        // A model only scores the races its run covered; a 404 means "nothing for this race".
        if (e.status === 404) setNotCovered(true)
        else setError(e.message)
      })

    // A race without geometry leaves the page in lap mode; the next race that has it must not
    // stay stuck there.
    setMode(race?.capabilities?.track ? 'animated' : 'laps')
    if (race?.capabilities?.track) {
      setLoadingTrack(true)
      api.track(raceId, { signal: controller.signal })
        .then((value) => {
          setManifest(value)
          buffer.current = new ProgressBuffer(raceId, value)
          return buffer.current.ensure(0).then(() => setBuffered(buffer.current.loaded))
        })
        .catch((e) => e.name !== 'AbortError' && setError(e.message))
        .finally(() => setLoadingTrack(false))
    }
    return () => controller.abort()
  }, [raceId, inRaceModelId, race])

  // ---------- the clock ----------

  useEffect(() => {
    if (!playing || !manifest) return
    let last = performance.now()
    let raf = 0
    const tick = (stamp) => {
      const dt = Math.min(1, (stamp - last) / 1000)
      last = stamp
      const ready = buffer.current?.loadedS ?? 0
      // Never run past what has been fetched: the replay waits rather than extrapolating.
      nowRef.current = Math.min(nowRef.current + dt * playbackSpeed, ready, manifest.durationS)
      if (nowRef.current >= manifest.durationS) { setUiNow(nowRef.current); setPlaying(false); return }
      raf = requestAnimationFrame(tick)
    }
    raf = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(raf)
  }, [playing, playbackSpeed, manifest])

  // The clock text and scrubber refresh on a slow timer, not with the animation.
  useEffect(() => {
    if (!manifest) return
    const id = setInterval(() => setUiNow(nowRef.current), 200)
    return () => clearInterval(id)
  }, [manifest])

  // Keep the buffer ahead of the playhead.
  useEffect(() => {
    if (!buffer.current || !manifest) return
    buffer.current.ensure(nowRef.current)
      .then(() => buffer.current && setBuffered(buffer.current.loaded))
      .catch((e) => setError(e.message))
  }, [uiNow, manifest, buffered])

  // ---------- running order and lap ----------

  const handleOrder = useCallback((ranked) => {
    setOrder(ranked)
    const raw = Math.max(...ranked.map((car) => car.lap))
    setLeaderLap((current) => (raw > current ? raw : current))
  }, [])

  const cappedLap = useMemo(() => {
    const available = lapManifest?.availableLaps
    if (!available?.length) return leaderLap
    return Math.min(Math.max(leaderLap, available[0]), available[available.length - 1])
  }, [leaderLap, lapManifest])

  // Probabilities step at whole laps, so this refetches only when the leader's lap changes.
  useEffect(() => {
    if (!raceId || !cappedLap || !lapManifest?.availableLaps.includes(cappedLap)) return
    const cacheKey = `${raceId}:${inRaceModelId}:${cappedLap}`
    const cached = snapshotCache.current.get(cacheKey)
    if (cached) { setSnapshot(cached); return }
    const controller = new AbortController()
    api.lap(raceId, cappedLap, inRaceModelId, { signal: controller.signal })
      .then((value) => {
        snapshotCache.current.set(cacheKey, value)
        setSnapshot(value)
        setDriverId((current) =>
          value.drivers.some((d) => d.driverId === current) ? current : value.drivers[0]?.driverId || '')
      })
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => controller.abort()
  }, [raceId, cappedLap, inRaceModelId, lapManifest, setDriverId])

  // One adjacent snapshot supplies the small +/- change shown beside the top three. It is kept
  // separate from the selected driver's chart history because the running order needs all cars.
  useEffect(() => {
    setPreviousSnapshot(null)
    if (!raceId || !cappedLap || cappedLap <= 1 || !lapManifest?.availableLaps.includes(cappedLap - 1)) return undefined
    const controller = new AbortController()
    api.lap(raceId, cappedLap - 1, inRaceModelId, { signal: controller.signal })
      .then(setPreviousSnapshot)
      .catch((e) => e.name !== 'AbortError' && setPreviousSnapshot(null))
    return () => controller.abort()
  }, [raceId, cappedLap, inRaceModelId, lapManifest])

  useEffect(() => {
    if (!driverId || !cappedLap) return
    const controller = new AbortController()
    // Every installed model, in parallel. A model whose backtest does not cover this race
    // answers 404, and that is an ordinary answer - it means one fewer line, not an error, so it
    // is swallowed per model rather than failing the whole fetch.
    const ids = comparable.length ? comparable : [inRaceModelId]
    Promise.all(ids.map((id) => api.history(raceId, driverId, cappedLap, id, { signal: controller.signal })
      .then((value) => [id, value.history])
      .catch((e) => {
        if (e.name === 'AbortError') throw e
        return [id, null]
      })))
      .then((pairs) => setHistories(Object.fromEntries(pairs.filter(([, rows]) => rows?.length))))
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => controller.abort()
  }, [raceId, driverId, cappedLap, comparable, inRaceModelId])

  // ---------- pit stops ----------

  const eventTick = Math.floor(uiNow / 5)
  useEffect(() => {
    if (!manifest || !raceId) return
    api.trackEvents(raceId, Math.floor(nowRef.current))
      .then(({ events }) => {
        const fresh = events.filter((e) => !seenEvents.current.has(`${e.driverNumber}:${e.atS}`))
        if (!fresh.length) return
        fresh.forEach((e) => seenEvents.current.add(`${e.driverNumber}:${e.atS}`))
        // Only mark stops that just happened; scrubbing far ahead should not replay old ones.
        const recent = fresh.filter((e) => nowRef.current - e.atS < 45)
        if (!recent.length) return
        setPitFlashes((currentSet) => {
          const next = new Set(currentSet)
          recent.forEach((e) => {
            next.add(e.driverNumber)
            clearTimeout(pitTimers.current.get(e.driverNumber))
            pitTimers.current.set(e.driverNumber, setTimeout(() => {
              setPitFlashes((inner) => {
                const after = new Set(inner)
                after.delete(e.driverNumber)
                return after
              })
            }, 6000))
          })
          return next
        })
      })
      .catch(() => {})
  }, [manifest, raceId, eventTick])

  useEffect(() => {
    if (!manifest) return undefined
    const onKey = (event) => {
      const tag = event.target?.tagName
      if (tag === 'INPUT' || tag === 'SELECT' || tag === 'TEXTAREA') return
      if (event.code === 'Space') { event.preventDefault(); setPlaying((v) => !v) }
      else if (event.key === 'ArrowLeft') { setPlaying(false); seekRef.current(nowRef.current - 15) }
      else if (event.key === 'ArrowRight') { setPlaying(false); seekRef.current(nowRef.current + 15) }
      else return
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [manifest])

  // ---------- derived ----------

  const selectedIndex = useMemo(() => {
    if (!snapshot || !manifest) return -1
    const row = snapshot.drivers.find((d) => d.driverId === driverId)
    return manifest.drivers.findIndex((d) => d.code === row?.code)
  }, [snapshot, manifest, driverId])

  const selectedNumber = useMemo(() => {
    if (!snapshot || !manifest) return null
    const row = snapshot.drivers.find((d) => d.driverId === driverId)
    return manifest.drivers.find((d) => d.code === row?.code)?.driverNumber ?? null
  }, [snapshot, manifest, driverId])

  const orderWithProb = useMemo(() => {
    if (!order.length) return order
    const byCode = new Map((snapshot?.drivers || []).map((d) => [d.code, d]))
    const previousByCode = new Map((previousSnapshot?.drivers || []).map((d) => [d.code, d]))
    return order.map((car) => {
      const current = byCode.get(car.code)?.winProbability
      const previous = previousByCode.get(car.code)?.winProbability
      return {
        ...car,
        winProbability: current ?? null,
        winDelta: current != null && previous != null ? current - previous : null,
      }
    })
  }, [order, snapshot, previousSnapshot])

  const shownDriver = useMemo(() => {
    if (hovered) return hovered
    if (!manifest || selectedIndex < 0) return null
    return manifest.drivers[selectedIndex] || null
  }, [hovered, manifest, selectedIndex])

  const shownRow = useMemo(
    () => snapshot?.drivers.find((d) => d.code === shownDriver?.code) || null,
    [snapshot, shownDriver],
  )

  const shownOrder = useMemo(
    () => order.find((car) => car.driverNumber === shownDriver?.driverNumber) || null,
    [order, shownDriver],
  )

  const leaderOnTrack = order[0] || null

  const selectByCar = useCallback((car) => {
    const row = snapshot?.drivers.find((d) => d.code === car.code)
    if (row) setDriverId(row.driverId)
  }, [snapshot, setDriverId])

  // Real lap-completion times for the selected driver, read out of the revealed positions.
  // The previous version spread laps evenly across the elapsed time, so every point moved as the
  // replay played and the same curve had a different shape at 13:57 than at 1:36:41.
  const crossings = useMemo(() => {
    if (!manifest || !buffer.current || buffered === 0 || selectedIndex < 0) return []
    return lapCrossings(manifest, buffer.current, selectedIndex)
  }, [manifest, buffered, selectedIndex])

  const lapToTime = useCallback((lap) => {
    if (lap <= 1) return 0
    return crossings[lap - 2] ?? null
  }, [crossings])

  const stoppage = manifest?.stoppages?.find((span) => uiNow >= span.fromS - 2 && uiNow < span.toS)
  const canAnimate = Boolean(manifest) && mode === 'animated'
  const selected = snapshot?.drivers.find((d) => d.driverId === driverId)
  // Why each model says what it says, for the selected driver at the lap on screen.
  //
  // Cleared the moment any of race, lap, driver or model set changes, before the new text
  // arrives. Showing the previous lap's reasons beside this lap's probabilities is the one
  // failure this panel must not have: both halves look current and only one of them is.
  const [explanations, setExplanations] = useState({})
  const [explainNote, setExplainNote] = useState('')
  const [provenance, setProvenance] = useState(null)

  useEffect(() => {
    setExplanations({})
    setExplainNote('')
    setProvenance(null)
    if (!driverId || !cappedLap || !comparable.length) return undefined
    const controller = new AbortController()
    Promise.all(explainable(comparable, race).map((id) => api.raceExplanation(raceId, cappedLap, driverId, id, { signal: controller.signal })
      .then((value) => [id, value, null])
      .catch((e) => {
        if (e.name === 'AbortError') throw e
        return [id, null, e]
      })))
      .then((pairs) => {
        setExplanations(Object.fromEntries(pairs.filter(([, v]) => v?.lines?.length)))
        setProvenance(pairs.find(([, v]) => v)?.[1]?.provenance || null)
        if (!pairs.some(([, v]) => v?.lines?.length)) {
          const errors = pairs.map(([, , e]) => e).filter(Boolean)
          setExplainNote(errors.some((e) => e.status === 503)
            ? 'Explanation packs have not been generated for this race yet.'
            : errors.some((e) => e.status === 404)
              ? 'This explanation pack has no entry for the selected driver at this lap.'
              : errors[0]?.message || 'No explanation was returned for this lap.')
        }
      })
      .catch(() => { /* aborted by the next lap */ })
    return () => controller.abort()
  }, [raceId, cappedLap, driverId, comparable, race])

  const bufferedS = buffered / (manifest?.sampleHz || 4)

  // Seeking is not limited to what is already fetched. The lap view has always let you jump to
  // any lap, and the discipline ADR-002 asks for is about what the response contains, not about
  // where the viewer may move the playhead: positions are still served only up to where they
  // have navigated. Cars hold their last known place until the gap is fetched.
  const seek = (seconds) => {
    const target = Math.max(0, Math.min(seconds, manifest?.durationS ?? 0))
    nowRef.current = target
    setUiNow(target)
    buffer.current?.ensure(target)
      .then(() => buffer.current && setBuffered(buffer.current.loaded))
      .catch((e) => setError(e.message))
  }
  seekRef.current = seek

  return <div className="stack replay-page">
    <div className="page-head">
      <h1>Race Replay</h1>
      <div className="status-pills">
        <span className="pill mono">{canAnimate ? clock(uiNow) : 'Lap view'}</span>
        {canAnimate && uiNow > bufferedS + 0.5 && <span className="pill">Buffering…</span>}
        <span className="pill">Historical</span>
      </div>
    </div>

    <div className="replay-pickers">
      <label>
        <span className="small muted">Race</span>
        <select value={raceId} onChange={(event) => changeRace(event.target.value)} disabled={!races.length}>
          {!races.length && <option>Loading races…</option>}
          {replayRaces.map((item) => (
            <option key={item.raceId} value={item.raceId}>
              {item.season} R{item.round} · {item.name}
              {item.capabilities.track ? ' · animated' : ' · lap replay'}
            </option>
          ))}
        </select>
      </label>
      <label>
        <span className="small muted">Model</span>
        <select value={inRaceModelId} onChange={(event) => setInRaceModelId(event.target.value)}>
          {releaseModels.map((model) => (
            <option key={model.id} value={model.id} disabled={!model.available}>
              {modelName(model.id, model.name)}{model.available ? '' : ' · not installed'}
            </option>
          ))}
        </select>
      </label>
    </div>

    {notCovered && (
      <Notice kind="warning">
        <b>This model has no predictions for this race.</b> It was backtested over one period only.
        Pick a race it covers, or switch to the deployed model.
      </Notice>
    )}
    {!race?.capabilities.replay && (
      <Notice kind="warning">
        <b>Replay unavailable for this race.</b> Install the exported in-race <code>predictions.parquet</code>.
      </Notice>
    )}
    {error && <Notice kind="error">{error}</Notice>}
    {stoppage && (
      <Notice kind="warning">
        <b>Race stopped.</b> The field is stationary until {clock(stoppage.toS)} — a red flag.{' '}
        <button className="btn small" onClick={() => seek(stoppage.toS)}>Skip the stoppage</button>
      </Notice>
    )}
    {manifest?.missingDrivers?.length > 0 && (
      <Notice>
        {manifest.missingDrivers.map((d) => d.code || d.driverNumber).join(', ')} not shown on track:
        OpenF1 has no race position data for {manifest.missingDrivers.length === 1 ? 'that car' : 'those cars'}.
        {' '}They still appear in the timing tower.
      </Notice>
    )}
    {loadingTrack && <Loading label="Loading track geometry…" />}

    {canAnimate && (
      <div className="track-stage">
        <div className="track-wrap">
          <div className="track-head">
            <b>On track</b>
            <span className="small muted mono">
              {clock(uiNow)} / {clock(manifest.durationS)} · lap {cappedLap || 1}{lapManifest?.lastAvailableLap ? ` / ${lapManifest.lastAvailableLap}` : ''}
            </span>
          </div>
          <div className="track-overlay">
            {leaderOnTrack && (
              <div className="race-status">
                <span className="rs-label">Leader</span>
                <span className="rs-leader" style={{ '--team': leaderOnTrack.colour }}>
                  {leaderOnTrack.code}
                </span>
                <span className="rs-sep" />
                <span className="rs-label">Lap</span>
                <b>{cappedLap || 1}{lapManifest?.lastAvailableLap ? ` / ${lapManifest.lastAvailableLap}` : ''}</b>
                <span className="rs-sep" />
                <span className="rs-label">Running</span>
                <b>{order.length}</b>
              </div>
            )}
            <div className="track-legend">
              <span><i className="lg-leader" />Leader</span>
              <span><i className="lg-lapped" />Lapped, laps down</span>
              <span><i className="lg-pit" />In the pits</span>
            </div>
            <DriverCard
              driver={shownDriver}
              row={shownRow}
              position={shownOrder?.position}
              lap={shownOrder?.lap}
              lapsDown={leaderOnTrack && shownOrder ? Math.max(0, leaderOnTrack.lap - shownOrder.lap) : 0}
            />
          </div>
          <TrackMap
            manifest={manifest}
            bufferRef={buffer}
            nowRef={nowRef}
            selectedId={driverId}
            selectedNumber={selectedNumber}
            onSelect={selectByCar}
            onOrder={handleOrder}
            pitFlashes={pitFlashes}
            onHover={setHovered}
          />
          <p className="small muted track-caption">
            Position along the track is measured. Which side of the track a car is drawn on is not:
            OpenF1 does not report it, so cars close together are fanned out by running order.
          </p>
        </div>
        <aside className="order-panel">
          <div className="track-head"><b>Running order</b><span className="small muted">live, from position on track</span></div>
          <RunningOrder order={orderWithProb} count={5} selectedNumber={selectedNumber}
            onSelect={selectByCar} lap={cappedLap} />
          {selected && (
            <div className="order-focus">
              <DriverTag code={selected.code} team={selected.team} />
              <div className="focus-prob"><span className="small muted">Win · lap {cappedLap}</span><b>{pct(selected.winProbability)}</b></div>
              <div className="focus-prob"><span className="small muted">Podium</span><b>{pct(selected.podiumProbability)}</b></div>
            </div>
          )}
        </aside>
      </div>
    )}

    <div className="transport">
      <button className="btn" onClick={() => { setPlaying(false); seek(0) }}>Reset</button>
      <button className="btn" disabled={!canAnimate} onClick={() => seek(nowRef.current - 30)}>−30s</button>
      <button className="btn primary play" disabled={!canAnimate} onClick={() => setPlaying((v) => !v)}>
        {playing ? 'Pause' : 'Play'}
      </button>
      <button className="btn" disabled={!canAnimate} onClick={() => seek(nowRef.current + 30)}>+30s</button>
      <div className="scrub">
        {/* How much of the race has been fetched; the scrubber cannot go past it. */}
        <div className="scrub-buffer"
          style={{ width: `${Math.min(100, (bufferedS / (manifest?.durationS || 1)) * 100)}%` }} />
        <input
          className="slider" type="range" min="0" step="1"
          max={Math.floor(manifest?.durationS ?? 0)}
          value={Math.floor(uiNow)}
          onChange={(event) => { setPlaying(false); seek(Number(event.target.value)) }}
          disabled={!canAnimate} aria-label="Race time"
        />
      </div>
      <select value={playbackSpeed} onChange={(event) => setPlaybackSpeed(Number(event.target.value))}
        aria-label="Playback speed">
        {[1, 2, 4, 10, 30, 60].map((value) => <option key={value} value={value}>{value}×</option>)}
      </select>
      {manifest && (
        <div className="seg small">
          <button className={mode === 'animated' ? 'on' : ''} onClick={() => setMode('animated')}>Track</button>
          <button className={mode === 'laps' ? 'on' : ''} onClick={() => { setMode('laps'); setPlaying(false) }}>Laps</button>
        </div>
      )}
    </div>

    {snapshot && (
      <div className="stack replay-snapshot">
        <div className="grid-2">
          <TimingTower
            drivers={snapshot.drivers}
            lap={cappedLap}
            selectedId={driverId}
            onSelect={setDriverId}
          />
          <Card
            title={`${selected?.code || 'Driver'} probability`}
            right={<div className="seg small" aria-label="Select probability chart">
              <button className={metric === 'win' ? 'on' : ''} onClick={() => setMetric('win')}>Win</button>
              <button className={metric === 'podium' ? 'on' : ''} onClick={() => setMetric('podium')}>Podium</button>
            </div>}
          >
            {comparable.length > 1 && (
              <div className="chart-controls">
                <ModelSwitch models={comparable} active={inRaceModelId} onSelect={setInRaceModelId} />
              </div>
            )}
            <HistoryChart histories={histories} models={comparable} activeModel={inRaceModelId}
              metric={metric} lapToTime={lapToTime}
              nowS={Math.round(uiNow)} durationS={Math.max(uiNow, 120)} />
            {comparable.length > 1 && familiar && (
              <p className="small muted">
                Every model with a backtest covering this race, on the same axes — the selected
                one filled, the rest thin. The three candidates (conditional logit, LightGBM, EBM)
                share a feature set and a backtest protocol and the evaluation could not separate
                them, so where their lines diverge is where that tie actually mattered. The
                logistic entries are the earlier baselines and were measured differently; read
                them as context, not as a fourth contender.
              </p>
            )}
          </Card>
        </div>
        <Card
          title={`Why, at lap ${cappedLap}`}
          right={comparable.length > 1
            ? <ModelSwitch models={comparable} active={inRaceModelId} onSelect={setInRaceModelId} />
            : null}
        >
          <Explanations
            explanations={explanations}
            models={comparable}
            active={inRaceModelId}
            driverCode={selected?.code}
            lap={cappedLap}
            note={explainNote}
          />
          {provenance && familiar && (
            <p className="small muted track-caption">
              <b>How these were produced.</b> The model was refit on {provenance.refitFrom}; the
              backtest does not keep the fitted object that produced each published probability,
              so this is <b>not</b> that same object.
                {/* "Not checked" and "checked" are different states, so this asks how many
                    probabilities were compared rather than whether the field exists. */}
                {provenance.verification?.checked > 0
                  ? <> It was checked against the published artifact:{' '}
                    <b>{provenance.verification.matched} of {provenance.verification.checked}</b>
                    {' '}probabilities reproduced
                    {/* The tolerance is a number in the manifest, which is right - it is a
                        threshold, not a label - but 0.000001 is harder to read than 1e-6. */}
                    {provenance.verification.tolerance
                      ? ` to ${Number(provenance.verification.tolerance).toExponential()}`
                      : ''}.</>
                  : <> No reproduction check has been run against the published probabilities, so
                    the agreement between these reasons and the numbers beside them is unverified.</>}
            </p>
          )}
        </Card>
      </div>
    )}
    {!snapshot && !error && !notCovered && race?.capabilities.replay && !loadingTrack
      && <Loading label="Loading race…" />}
  </div>
}
