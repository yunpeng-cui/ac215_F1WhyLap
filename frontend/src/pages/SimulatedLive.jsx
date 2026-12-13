import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { AdvancedToggle, Notice, Loading, teamColor } from '../components/ui.jsx'
import TimingTower from '../components/TimingTower.jsx'
import ProbabilityChart from '../components/ProbabilityChart.jsx'
import ModelSwitch from '../components/ModelSwitch.jsx'
import Explanations from '../components/Explanations.jsx'
import RaceCommentary from '../components/RaceCommentary.jsx'
import TrackMap from '../components/TrackMap.jsx'
import DriverCard from '../components/DriverCard.jsx'
import RaceChat from '../components/RaceChat.jsx'
import FieldTower from '../components/FieldTower.jsx'
import LapRail, { keyMoments } from '../components/LapRail.jsx'
import RaceGrid from '../components/RaceGrid.jsx'
import { ProgressBuffer, lapCrossings, lapSeekTime, revealThroughLap, clock } from '../data/replay.js'
import StartLights from '../components/StartLights.jsx'
import { explainable, useAdvanced } from '../data/mlFamiliarity.js'

// How fast race time runs against wall-clock time. A Mexico lap is about 80 seconds, so 4x puts
// a lap on screen every 20 seconds - fast enough to watch, slow enough to read the commentary.
// Labelled as what it is: a multiple of real race time, not an invented "lap pace".
const SPEEDS = [1, 2, 4, 8]
// Seconds of race time to keep fetched ahead of the playhead, so the cars never run out of road.
const LOOKAHEAD_S = 180
const CHART_CARS = 5

/**
 * A finished race, played forward one lap at a time, as one workspace: the field on the left, the
 * probability curve over the reasons in the middle, the track, commentary and the Race Agent on the
 * right. What is happening, who is likely to win and why the model moved are all on one screen.
 *
 * What it is NOT is a scrubber. The race clock only runs forward and the page only ever holds what
 * it would have known at this lap. Two things look backwards, and both stay inside what has already
 * been revealed: selecting an earlier lap (on the lap rail, the curve or the whole-race grid) reads
 * that lap's reasons again without moving the clock, and the whole-race grid draws only laps played.
 *
 * That is a choice about what this page is, not the mechanism that keeps the agent honest. The gate
 * is `visible_through_lap()` in the API's tool layer, driven by the lap counter below, and the
 * context the agent receives is always the race lap - never a lap being looked back at. What a
 * response may contain is bounded by the lap asked for, which is what ADR-002 is about.
 */
export default function SimulatedLive() {
  const {
    races, raceId, changeRace, preRaceModelId, inRaceModelId, setInRaceModelId, playbackSpeed, setPlaybackSpeed,
  } = useApp()
  const [advanced] = useAdvanced()
  const [models, setModels] = useState([])
  // Zero means the field is still on the grid. A lap snapshot becomes visible only after that
  // lap has actually been completed by the race clock.
  const [lap, setLap] = useState(0)
  const [firstAvailableLap, setFirstAvailableLap] = useState(1)
  const [maxLap, setMaxLap] = useState(0)
  const [playing, setPlaying] = useState(false)
  // The speed is the app-wide preference, so the default chosen in Settings is the one used here
  // and a change made here is remembered.
  const speed = SPEEDS.includes(playbackSpeed) ? playbackSpeed : SPEEDS[0]
  const setSpeed = setPlaybackSpeed
  const [snapshot, setSnapshot] = useState(null)
  const [preRace, setPreRace] = useState(null)
  const [laps, setLaps] = useState([])
  const [explanations, setExplanations] = useState({})
  const [explainNote, setExplainNote] = useState('')
  const [explainLoading, setExplainLoading] = useState(false)
  const [error, setError] = useState('')
  const [metric, setMetric] = useState('win')
  // A lap already played that the viewer is reading back. Never moves the race clock.
  const [inspect, setInspect] = useState(null)
  const [drawer, setDrawer] = useState(null)
  const history = useRef([])
  const chatInput = useRef(null)

  useEffect(() => { api.models('inRace').then(setModels).catch(() => {}) }, [])

  const comparableKey = models.filter((m) => m.release && m.available).map((m) => m.id).join(',')
  const comparable = useMemo(() => (comparableKey ? comparableKey.split(',') : []), [comparableKey])

  // Only the races these models actually scored. The app-wide list is the union across every
  // model, so it offers races the release candidates were never backtested over - and the page
  // would only find out by asking for a lap and being told there is none.
  const [playable, setPlayable] = useState([])
  useEffect(() => {
    if (!comparable.length) return undefined
    const controller = new AbortController()
    Promise.all(comparable.map((modelId) => api.racesForModel(modelId, { signal: controller.signal })))
      .then((lists) => {
        const shared = lists.reduce(
          (ids, items) => new Set([...ids].filter((id) => items.some((item) => item.raceId === id))),
          new Set(lists[0]?.map((item) => item.raceId) || []),
        )
        // Predictions from every release model are the requirement; a continuous track artifact
        // is not. Without one a race still has per-lap probabilities, commentary and a gated
        // agent - it is stepped by lap instead of animated, and the option says so.
        setPlayable((lists[0] || []).filter((item) => shared.has(item.raceId)))
      })
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => controller.abort()
  }, [comparable])

  // Move to a fully supported session if the app-wide race selector currently names a race these
  // models did not score. Prefer an explanation pack, but do not require one.
  useEffect(() => {
    if (!playable.length) return
    if (playable.some((item) => item.raceId === raceId)) return
    changeRace((playable.find((item) => item.capabilities?.explanations) || playable[0]).raceId)
  }, [playable, raceId, changeRace])

  const race = playable.find((r) => r.raceId === raceId) || races.find((r) => r.raceId === raceId) || null

  // Before lap one settles, use the genuinely pre-race export rather than showing an empty race
  // page. It is labelled separately because these are not the in-race model's probabilities.
  useEffect(() => {
    setPreRace(null)
    if (!raceId) return undefined
    const controller = new AbortController()
    api.prerace(raceId, preRaceModelId || 'expanded', { signal: controller.signal })
      .then(setPreRace)
      .catch((e) => { if (e.name !== 'AbortError') setPreRace(null) })
    return () => controller.abort()
  }, [raceId, preRaceModelId])

  // Which laps this race has predictions for. Also the end of the session.
  useEffect(() => {
    if (!raceId || !comparable.length) return undefined
    const controller = new AbortController()
    setError('')
    api.lapManifest(raceId, comparable[0], { signal: controller.signal })
      .then((value) => {
        // A backtest does not always score from lap 1 - the opening laps can be excluded - so the
        // session starts where the predictions start rather than at a lap with nothing behind it.
        setMaxLap(value.lastAvailableLap || 0)
        setFirstAvailableLap(value.firstAvailableLap || 1)
        setLap(0)
        requestedLap.current = 0
      })
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => controller.abort()
  }, [raceId, comparable])

  // Changing race restarts the session from the grid and throws away everything the old one said.
  // Carrying a chart or a commentary feed across races would put one race's words beside
  // another's numbers.
  useEffect(() => {
    setLap(0)
    setPlaying(false)
    setSnapshot(null)
    setLaps([])
    setExplanations({})
    setSelected('')
    setHovered(null)
    setOrder([])
    setInspect(null)
    setDrawer(null)
    history.current = []
    requestedLap.current = 0
  }, [raceId])

  // ---------- the track, and the clock that drives everything ----------
  //
  // Race time is the primary clock and the lap counter is derived from it: the cars move
  // continuously and the lap ticks over when somebody crosses the line.

  const [track, setTrack] = useState(null)
  const [buffered, setBuffered] = useState(0)
  const [selected, setSelected] = useState('')
  const [hovered, setHovered] = useState(null)
  const buffer = useRef(null)
  const nowRef = useRef(0)
  // A lap step whose clock move is still waiting on positions to be fetched. Its token lets the
  // newest step win: an older one that resolves late never moves the clock.
  const seekToken = useRef(0)
  const seekPending = useRef(false)
  // The highest lap asked for, ahead of the render that will show it, so two quick clicks are two
  // laps without computing anything inside a state updater.
  const requestedLap = useRef(0)

  useEffect(() => {
    setTrack(null)
    buffer.current = null
    setBuffered(0)
    nowRef.current = 0
    seekToken.current += 1
    seekPending.current = false
    if (!raceId) return undefined
    let cancelled = false
    api.track(raceId)
      .then((manifest) => {
        if (cancelled) return undefined
        buffer.current = new ProgressBuffer(raceId, manifest)
        setTrack(manifest)
        return buffer.current.ensure(0).then(() => !cancelled && setBuffered(buffer.current.loaded))
      })
      // A race with no track artifact is ordinary - the timing and the models carry the page.
      .catch(() => { if (!cancelled) setTrack(null) })
    return () => { cancelled = true }
  }, [raceId])

  // Keep the road ahead fetched - only ever up to the playhead plus a margin, so the page is never
  // holding positions from later in the race.
  useEffect(() => {
    if (!track || !buffer.current) return undefined
    const id = setInterval(() => {
      const current = buffer.current
      if (!current) return
      current.ensure(nowRef.current + LOOKAHEAD_S).catch(() => {})
      setBuffered(current.loaded)
    }, 1000)
    return () => clearInterval(id)
  }, [track])

  // Race time advances on its own clock while playing, clamped to what has actually been fetched.
  useEffect(() => {
    if (!playing) return undefined
    let raf = 0
    let previous = performance.now()
    const step = (stamp) => {
      const elapsed = Math.min(0.25, (stamp - previous) / 1000)
      previous = stamp
      const current = buffer.current
      // Held while a stepped lap's positions are still arriving, so Play never runs on from the
      // old time and then jumps; it continues from the stepped lap once the clock lands there.
      if (current && current.loaded > 0 && !seekPending.current) {
        nowRef.current = Math.min(current.loadedS, nowRef.current + elapsed * speed)
      }
      raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [playing, speed])

  // When each lap was completed, read out of the positions already revealed - never from a table
  // of lap times, which would state how far every car got and therefore the finishing order.
  const crossings = useMemo(() => {
    if (!track || !buffer.current || !buffered) return []
    return lapCrossings(track, buffer.current, 0)
  }, [track, buffered])

  // The lap counter follows the clock. Without a track artifact there is no clock to follow, so
  // the lap is stepped by hand instead and the page says so.
  const [uiTick, setUiTick] = useState(0)
  useEffect(() => {
    if (!playing || !track) return undefined
    const id = setInterval(() => setUiTick((n) => n + 1), 250)
    return () => clearInterval(id)
  }, [playing, track])
  useEffect(() => {
    if (!track || !crossings.length) return
    // `crossings` contains completion times: zero crossings means pre-start/lap 1 in progress,
    // not a completed lap-1 snapshot.
    const reached = crossings.filter((t) => t <= nowRef.current).length
    setLap((current) => {
      const available = reached >= firstAvailableLap ? reached : 0
      // The lap never goes backwards even if `crossings` briefly shortens while a fetch is in flight.
      const next = Math.min(Math.max(current, available), maxLap || available)
      if (next >= (maxLap || next) && playing) setPlaying(false)
      return next
    })
  }, [uiTick, crossings, maxLap, playing, track, firstAvailableLap])

  const hasDynamics = Boolean(race?.capabilities?.dynamics)

  // One lap, from every release model, assembled into the shape the live page's components read.
  // Each model is a separate request because each has its own exported predictions; they are the
  // same lap of the same race, so merging them is a join on driver id and nothing more.
  useEffect(() => {
    if (!raceId || !lap || !comparable.length) return undefined
    const controller = new AbortController()
    // Next-lap outlook (race dynamics), fetched with the lap so the tower, the card and the
    // commentary all describe the same moment. Optional: a race without it simply shows none.
    const outlookRequest = hasDynamics
      ? api.dynamics(raceId, lap, { signal: controller.signal })
        .catch((e) => { if (e.name === 'AbortError') throw e; return null })
      : Promise.resolve(null)
    Promise.all([Promise.all(comparable.map((id) => api.lap(raceId, lap, id, { signal: controller.signal })
      .then((value) => [id, value])
      .catch((e) => { if (e.name === 'AbortError') throw e; return [id, null] }))), outlookRequest])
      .then(([pairs, outlook]) => {
        const found = pairs.filter(([, v]) => v)
        if (!found.length) return
        const primary = found.find(([id]) => id === inRaceModelId) || found[0]
        const byModel = new Map(found.map(([id, v]) => [id, new Map(v.drivers.map((d) => [d.driverId, d]))]))
        const codeOf = new Map(primary[1].drivers.map((d) => [d.driverId, d.code]))
        const withAhead = (f) => (f ? { ...f, aheadCode: codeOf.get(f.aheadDriverId) || null, trainedThrough: outlook.trainedThrough } : null)
        const outlookBy = new Map((outlook?.drivers || []).map((f) => [f.driverId, withAhead(f)]))
        const checkedBy = new Map((outlook?.checked || []).map((f) => [f.driverId, withAhead(f)]))
        const drivers = primary[1].drivers
          .slice()
          .sort((a, b) => (a.position ?? 99) - (b.position ?? 99))
          .map((d, index) => ({
            ...d,
            order: index + 1,
            lap,
            lapsDown: 0,
            outlook: outlookBy.get(d.driverId) || null,
            checked: checkedBy.get(d.driverId) || null,
            winProbabilityBy: Object.fromEntries(
              found.map(([id]) => [shortName(id), byModel.get(id)?.get(d.driverId)?.winProbability]).filter(([, v]) => v != null),
            ),
            podiumProbabilityBy: Object.fromEntries(
              found.map(([id]) => [shortName(id), byModel.get(id)?.get(d.driverId)?.podiumProbability]).filter(([, v]) => v != null),
            ),
          }))
        const assembled = {
          sessionKey: raceId,
          eventName: race?.name || raceId,
          lap,
          totalLaps: maxLap || lap,
          updatedAt: new Date().toISOString(),
          drivers,
          models: found.map(([id]) => shortName(id)),
          primaryModel: shortName(primary[0]),
          podiumModels: found.map(([id]) => shortName(id)),
          fresh: true,
          simulated: true,
        }
        setSnapshot(assembled)
        // The curve is built from the laps this session has actually played, not fetched whole:
        // a chart that already knows lap 60 while the page is on lap 12 is a different page.
        history.current = [...history.current.filter((row) => row.lap < lap), { lap, drivers }]
        setLaps(history.current)
      })
      .catch(() => { /* superseded by the next lap */ })
    return () => controller.abort()
  }, [raceId, lap, comparable, inRaceModelId, race?.name, maxLap, hasDynamics])

  const activeShort = shortName(inRaceModelId)
  // The lap the reasons are about: the race lap, or an earlier one being read back.
  const whyLap = inspect && inspect < lap ? inspect : lap
  const whyRows = useMemo(
    () => laps.find((row) => row.lap === whyLap)?.drivers || snapshot?.drivers || [],
    [laps, whyLap, snapshot],
  )
  const favouriteAt = (rows) => rows.slice().sort((a, b) => (b.winProbability ?? 0) - (a.winProbability ?? 0))[0]
  const favourite = favouriteAt(snapshot?.drivers || [])
  // Whose reasons: the car the viewer picked, or the model's favourite at that lap.
  const whyDriverId = (selected && whyRows.some((d) => d.driverId === selected) ? selected : favouriteAt(whyRows)?.driverId) || ''

  // Cleared the moment the race, lap, driver or model set changes, before the new text arrives.
  // Showing the previous lap's reasons beside this lap's numbers is the one failure this panel
  // must not have: both halves look current and only one of them is.
  useEffect(() => {
    setExplanations({})
    setExplainNote('')
    setExplainLoading(false)
    if (!raceId || !whyLap || !whyDriverId || !comparable.length) return undefined
    const controller = new AbortController()
    setExplainLoading(true)
    Promise.all(explainable(comparable, race).map((id) => api.raceExplanation(raceId, whyLap, whyDriverId, id, { signal: controller.signal })
      .then((value) => [shortName(id), value, null])
      .catch((e) => { if (e.name === 'AbortError') throw e; return [shortName(id), null, e] })))
      .then((results) => {
        const withLines = results.filter(([, v]) => v?.lines?.length)
        setExplanations(Object.fromEntries(withLines.map(([id, value]) => [id, value])))
        setExplainNote(withLines.length ? '' : explainReason(results))
        setExplainLoading(false)
      })
      .catch(() => {})
    return () => controller.abort()
  }, [raceId, whyLap, whyDriverId, comparable, race])

  // Who and which lap the explanation on screen is actually about, from the response itself.
  const explained = explanations[activeShort] || Object.values(explanations)[0]
  const explainedCode = whyRows.find((d) => d.driverId === explained?.driverId)?.code
    || whyRows.find((d) => d.driverId === whyDriverId)?.code

  // What the timing shows changed for the car being explained, for laps the model's reasons do not
  // cover. Facts read straight off two lap snapshots; no cause is inferred.
  const timingFallback = useMemo(() => {
    const now = whyRows.find((d) => d.driverId === whyDriverId)
    if (!now) return null
    const previousLap = laps.filter((row) => row.lap < whyLap).at(-1)
    const before = previousLap?.drivers.find((d) => d.driverId === whyDriverId)
    const facts = []
    if (before?.position != null && now.position != null) {
      facts.push(before.position === now.position
        ? `Held P${now.position}.`
        : `${now.position < before.position ? 'Up' : 'Down'} from P${before.position} to P${now.position}.`)
    }
    if (now.position > 1 && now.gapToLeader != null) {
      const was = before?.gapToLeader
      facts.push(`${Number(now.gapToLeader).toFixed(1)}s behind the leader${was != null && before.position > 1 ? ` (was ${Number(was).toFixed(1)}s)` : ''}.`)
    }
    const tyre = now.compound ? now.compound.toLowerCase() : null
    if (before && now.stops > before.stops) facts.push(`Pitted this lap${tyre ? ` — now on ${tyre} tyres` : ''}.`)
    else if (tyre && now.tyreLife != null) facts.push(`On ${Math.round(now.tyreLife)}-lap-old ${tyre} tyres, ${now.stops ?? 0} stop${now.stops === 1 ? '' : 's'} so far.`)
    return { name: now.code, before: before?.winProbability ?? null, now: now.winProbability ?? null, facts }
  }, [whyRows, whyDriverId, laps, whyLap])

  const colours = useMemo(() => new Map((track?.drivers || []).map((d) => [d.code, d.colour])), [track])
  const colourOf = useCallback((code, team) => colours.get(code) || teamColor(team), [colours])

  // The leading cars by the highlighted model, plus the selected car even when it is nowhere near
  // the front - picking a car and then not finding it on the chart is worse than a sixth line.
  const series = useMemo(() => {
    if (!laps.length || !snapshot) return []
    const latest = laps.at(-1).drivers
    const ranked = latest.slice().sort((a, b) => (b.winProbability ?? 0) - (a.winProbability ?? 0))
    const shown = ranked.slice(0, CHART_CARS)
    if (selected && !shown.some((d) => d.driverId === selected)) {
      const extra = ranked.find((d) => d.driverId === selected)
      if (extra) shown.push(extra)
    }
    return shown.map((driver) => {
      const rows = laps.map((row) => ({ lap: row.lap, car: row.drivers.find((d) => d.driverId === driver.driverId) }))
        .filter((row) => row.car)
      return {
        driverId: driver.driverId,
        code: driver.code,
        colour: colourOf(driver.code, driver.team),
        laps: rows.map((r) => r.lap),
        win: rows.map((r) => r.car.winProbability ?? 0),
        podium: rows.map((r) => r.car.podiumProbability ?? 0),
        winBy: Object.fromEntries((snapshot.models || []).map((m) => [m, rows.map((r) => r.car.winProbabilityBy?.[m] ?? 0)])),
        podiumBy: Object.fromEntries((snapshot.models || []).map((m) => [m, rows.map((r) => r.car.podiumProbabilityBy?.[m] ?? 0)])),
      }
    })
  }, [laps, snapshot, selected, colourOf])

  const moments = useMemo(() => keyMoments(laps), [laps])

  // The start sequence runs when the viewer starts the race from its first lap, and at no other
  // time: not on load, not when the model changes, and once per race.
  const [lights, setLights] = useState(false)
  const [startedRace, setStartedRace] = useState('')
  const play = useCallback(() => {
    const starting = !playing
    if (starting && lap === 0 && startedRace !== raceId) {
      setStartedRace(raceId)
      setLights(true)
      // The clock starts when the lights go out, in `onDone` below, not on the click.
      return
    }
    setPlaying(starting)
  }, [playing, lap, startedRace, raceId])

  // Read during render rather than mirrored into state: `uiTick` is what re-renders, and keeping
  // the playhead itself in state would re-render the track map four times a second for nothing.
  const elapsed = nowRef.current
  const [order, setOrder] = useState([])
  // Stepping a lap moves the race clock with it when there is a track, to the moment that lap was
  // completed - otherwise the counter would say lap 4 while the cars still sat on the grid. Only
  // ever forward.
  //
  // The lap's completion is read out of the positions, and a step can go past what the playhead
  // has fetched (several quick clicks while paused), so the positions through that lap are fetched
  // first and the clock is moved when they arrive. The lap counter - and with it the snapshot,
  // chart and reasons - moves at once. Each step supersedes the last, so the newest lap wins and
  // the intermediate ones are never waited on. Playback holds while a move is pending.
  const step = useCallback((by) => {
    if (!maxLap) return
    const target = Math.min(Math.max(firstAvailableLap, Math.max(lap, requestedLap.current) + by), maxLap)
    requestedLap.current = Math.max(requestedLap.current, target)
    setLap((current) => Math.max(current, target))
    const current = buffer.current
    if (!track || !current) return
    const token = ++seekToken.current
    seekPending.current = true
    revealThroughLap(track, current, target, { stale: () => token !== seekToken.current || buffer.current !== current })
      .then((found) => {
        if (!found || token !== seekToken.current || buffer.current !== current) return
        const time = lapSeekTime(found, target, current.loadedS)
        if (time != null && time > nowRef.current) nowRef.current = time
        // Keep the usual road ahead of the new playhead, and redraw the clock even when paused.
        current.ensure(nowRef.current + LOOKAHEAD_S).catch(() => {})
      })
      .catch(() => {})
      .finally(() => {
        if (token !== seekToken.current) return
        seekPending.current = false
        if (buffer.current === current) setBuffered(current.loaded)
        setUiTick((n) => n + 1)
      })
  }, [maxLap, firstAvailableLap, lap, track])
  const selectByCar = useCallback((car) => {
    const row = snapshot?.drivers.find((driver) => driver.code === car.code)
      || preRace?.drivers?.find((driver) => driver.code === car.code)
    if (row) setSelected(row.driverId)
  }, [snapshot, preRace])
  const selectedCode = snapshot?.drivers.find((row) => row.driverId === selected)?.code
    || preRace?.drivers?.find((row) => row.driverId === selected)?.code
  const selectedNumber = track && selectedCode
    ? track.drivers.find((driver) => driver.code === selectedCode)?.driverNumber
    : null
  const shownDriver = hovered
    || (track && selectedNumber ? track.drivers.find((driver) => driver.driverNumber === selectedNumber) : null)
  const shownRow = snapshot?.drivers.find((driver) => driver.code === shownDriver?.code) || null
  const shownOrder = order.find((car) => car.driverNumber === shownDriver?.driverNumber) || null
  const leaderOnTrack = order[0] || null
  const mapInStep = !lap || (leaderOnTrack?.lap ?? 0) > lap

  // The field, for the tower: the lap's own classification, so order, gaps, tyres and the change
  // all describe the same moment. (The map beside it is the live picture between timing lines.)
  // Before lap one it is the grid, with the pre-race forecast as the win chance.
  const towerRows = useMemo(() => {
    const before = new Map((laps.at(-2)?.drivers || []).map((d) => [d.code, d]))
    if (snapshot) {
      return snapshot.drivers.map((row) => {
        const earlier = before.get(row.code)
        return {
          driverId: row.driverId,
          code: row.code,
          team: row.team,
          colour: colourOf(row.code, row.team),
          position: row.position,
          gapToLeader: row.gapToLeader ?? null,
          compound: row.compound,
          tyreLife: row.tyreLife,
          pitted: Boolean(earlier && row.stops > earlier.stops),
          winProbability: row.winProbability ?? null,
          winDelta: row.winProbability != null && earlier?.winProbability != null ? row.winProbability - earlier.winProbability : null,
          // Shown only when the model is confident (80% range excludes no change) and no SC/VSC/red
          gapTrend: row.outlook?.gapToCarAheadTrend || null,
          gapOutlook: row.outlook?.gapToCarAheadTrend
            ? { ...row.outlook.gapToCarAhead, aheadCode: row.outlook.aheadCode }
            : null,
        }
      })
    }
    return (preRace?.drivers || []).slice().sort((a, b) => a.grid - b.grid).map((d) => ({
      driverId: d.driverId, code: d.code, team: d.team, colour: colourOf(d.code, d.team),
      position: d.grid, winProbability: d.winProbability ?? null, winDelta: null,
    }))
  }, [snapshot, laps, preRace, colourOf])
  const mover = useMemo(() => towerRows.reduce((best, r) => (
    r.winDelta != null && Math.abs(r.winDelta) > Math.abs(best?.winDelta ?? 0) ? r : best), null), [towerRows])

  // Escape closes a drawer; nothing else on this page listens to the keyboard globally.
  useEffect(() => {
    if (!drawer) return undefined
    const onKey = (event) => { if (event.key === 'Escape') setDrawer(null) }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [drawer])

  if (!races.length) return <Loading label="Loading races…" />

  // The plain view draws one line per car; the advanced view adds the other models as faint lines.
  const chartModels = advanced || !snapshot?.models?.includes(activeShort) ? snapshot?.models : [activeShort]
  const leaderRow = snapshot?.drivers?.[0]
  const poleRow = (preRace?.drivers || []).slice().sort((a, b) => a.grid - b.grid)[0]
  const leaderCode = leaderRow?.code || poleRow?.code
  const secondRow = snapshot?.drivers?.[1]
  const favCode = favourite?.code
  const suggestions = snapshot ? [
    `Why did ${favCode}'s chance change on lap ${lap}?`,
    'Who can still win, and what would it take?',
    'How are the tyre strategies playing out?',
  ] : []

  return <div className="ws live-page replay-page">
    <section className="ws-status sim-controls" aria-label="Race status and playback">
      <div className="ws-title">
        <h1>Race Replay</h1>
        {/* Season and round: the same circuit appears once per season under one name. */}
        <select value={raceId} onChange={(event) => changeRace(event.target.value)} aria-label="Race">
          {playable.map((item) => (
            <option key={item.raceId} value={item.raceId}>
              {item.season} R{item.round} · {item.name}
              {item.capabilities?.track ? '' : ' · no track map'}
            </option>
          ))}
        </select>
      </div>
      <div className="ws-lap" aria-live="polite">
        {lap
          ? <><span className="k">Lap</span><span className="ws-lapnum">{lap}</span><span className="ws-lapof">/{maxLap}</span></>
          : <span className="ws-prestart">Before the start</span>}
      </div>
      {leaderCode && (
        <div className="ws-leader">
          <span className="k">{lap ? 'Leader' : 'Pole'}</span>
          <span className="ws-code" style={{ '--team': colourOf(leaderCode, leaderRow?.team || poleRow?.team) }}>{leaderCode}</span>
          <span className="ws-sub">
            {lap && secondRow?.gapToLeader != null ? `+${Number(secondRow.gapToLeader).toFixed(1)}s to ${secondRow.code}` : ''}
            {track && elapsed > 0 ? `${lap && secondRow ? ' · ' : ''}${clock(Math.round(elapsed))}` : ''}
          </span>
        </div>
      )}
      <LapRail total={maxLap} lap={lap} viewLap={whyLap} moments={moments} onPick={setInspect} />
      <div className="ws-transport">
        {/* Disabled through the start sequence: the race has not begun, so there is nothing to
            pause, and a second click would restart the lights on top of themselves. */}
        <button className="btn primary" onClick={play} disabled={!maxLap || lights || lap >= maxLap}>
          {lights ? 'Lights…' : playing ? 'Pause' : 'Play'}
        </button>
        <button className="btn" onClick={() => step(1)} disabled={!maxLap || lap >= maxLap}>Next lap</button>
        <div className="ws-speeds" role="group" aria-label="Playback speed">
          {SPEEDS.map((value) => (
            <button key={value} className={speed === value ? 'on' : ''} aria-pressed={speed === value}
              onClick={() => setSpeed(value)}>{value}×</button>
          ))}
        </div>
      </div>
      <button className="btn ws-ask" type="button" onClick={() => chatInput.current?.focus()} disabled={!snapshot}
        title={snapshot ? 'Ask about this race so far' : 'Available after the first lap'}>
        <span className="nav-agent-dot" aria-hidden="true" />Ask the agent
      </button>
    </section>

    <div className="ws-notices">
      {advanced && (
        <Notice kind="warning">
          <b>This is a recording of {race?.name || raceId}, not a live session.</b> The race clock only runs
          forward, so the page and the agent know exactly what they would have known at this lap and nothing
          after it. Earlier laps can be read back; later ones are never fetched.
          {' '}{track ? `Running at ${speed}× real time.` : 'Stepped by lap: this race has no track artifact.'}
          {' '}The <Link to="/live">Live page</Link> follows the session that is running now.
        </Notice>
      )}
      {error && <Notice kind="error">{error}</Notice>}
      <StartLights run={lights} onDone={() => { setLights(false); setPlaying(true) }} />
    </div>

    <div className="ws-grid replay-shell">
      <aside className="ws-tower" aria-label="The field">
        <FieldTower rows={towerRows} selectedId={selected} onSelect={setSelected}
          moverId={mover?.driverId} lap={lap}
          note={lap
            ? `Order, gaps, tyres and win chance from lap ${lap} timing. Δ is the change since lap ${laps.at(-2)?.lap ?? '—'}, in points.`
              + (hasDynamics ? ' ▲/▼: next-lap forecast of closing on / losing ground to the car ahead, shown only when the model is confident.' : '')
            : 'Grid order. Win chances are the pre-race forecast until the first lap is scored.'} />
      </aside>

      <section className="ws-centre replay-main" aria-label="Probability and explanation">
        {!snapshot ? (
          <div className="ws-pre">
            <div className="ws-head" style={{ padding: '14px 0 10px' }}>
              <h2>Pre-race outlook</h2>
              {advanced && <span className="ws-hint">Pre-race model · produced before lights out</span>}
            </div>
            {preRace?.drivers?.length ? (
              <div className="prestart-grid">
                {preRace.drivers.slice(0, 5).map((driver) => (
                  <div key={driver.driverId} className="prestart-driver">
                    <b>{driver.code}</b><span>Grid P{driver.grid}</span>
                    <strong>{(driver.winProbability * 100).toFixed(1)}%</strong><small>win</small>
                  </div>
                ))}
              </div>
            ) : <div className="empty">Loading…</div>}
            <p className="small muted track-caption">
              Press Play to start the race. These values were produced before lights out; the in-race models take
              over after the first completed lap, so the two stages are not presented as one continuous model.
            </p>
          </div>
        ) : (
          <>
            <div className="ws-head">
              <h2>{metric === 'win' ? 'Win' : 'Podium'} probability</h2>
              <div className="seg small" role="group" aria-label="Select probability chart">
                <button className={metric === 'win' ? 'on' : ''} aria-pressed={metric === 'win'} onClick={() => setMetric('win')}>Win</button>
                <button className={metric === 'podium' ? 'on' : ''} aria-pressed={metric === 'podium'} onClick={() => setMetric('podium')}>Podium</button>
              </div>
              {comparable.length > 1 && <ModelSwitch models={comparable} active={inRaceModelId} onSelect={setInRaceModelId} />}
              <button className="ws-link ws-hint" type="button" onClick={() => setDrawer('race')}
                title="Every car, every lap played: select a cell to read that driver at that lap">Whole race ⤢</button>
            </div>
            <div className="ws-chart">
              <ProbabilityChart
                series={series}
                metric={metric}
                models={chartModels}
                activeModel={activeShort}
                byModel={false}
                totalLaps={maxLap}
                throughLap={lap}
                selectedId={selected}
                onSelect={setSelected}
                inspectLap={whyLap !== lap ? whyLap : null}
                onLapClick={setInspect}
                moments={metric === 'win' ? moments : []}
              />
            </div>
            <div className="ws-why">
              {metric === 'podium' && (
                <p className="small muted" style={{ margin: '0 0 10px' }}>Reasons are given for the win chance; the podium curve above has no decomposition.</p>
              )}
              <Explanations
                explanations={explanations}
                models={snapshot.models}
                active={activeShort}
                driverCode={explainedCode}
                lap={whyLap}
                raceLap={lap}
                onBack={() => setInspect(null)}
                note={explainNote}
                loading={explainLoading}
                fallback={timingFallback}
                colour={colourOf(explainedCode, whyRows.find((d) => d.code === explainedCode)?.team)}
              />
            </div>
          </>
        )}
      </section>

      <aside className="ws-rail replay-rail" aria-label="Track, commentary and the Race Agent">
        {track && buffer.current && (
          <div className="rail-section rail-track">
            <div className="track-head">
              <b>{track.circuit} · on track</b>
              {/* Cars in this lap's timing, not dots on the map: the map keeps a retired car where it
                  stopped, so counting dots read "20 running" over an 18-car running order. */}
              <span className="small muted mono">{(snapshot?.drivers?.length || order.length) ? `${snapshot?.drivers?.length || order.length} running` : ''}</span>
            </div>
            <TrackMap
              manifest={track}
              bufferRef={buffer}
              nowRef={nowRef}
              selectedNumber={selectedNumber}
              onSelect={selectByCar}
              onOrder={setOrder}
              pitFlashes={null}
              onHover={setHovered}
              compact
            />
            {/* Where the car is on the map, only while the map is level with the lap counter: a
                stepped race whose positions have not caught up would otherwise give two places. */}
            <DriverCard
              driver={shownDriver}
              row={shownRow}
              position={mapInStep ? shownOrder?.position : null}
              lap={mapInStep ? shownOrder?.lap : null}
              lapsDown={mapInStep && leaderOnTrack && shownOrder ? Math.max(0, leaderOnTrack.lap - shownOrder.lap) : 0}
            />
            {advanced && (
              <p className="small muted track-caption">
                Position along the track is measured; which side a car is drawn on is not. Positions are held only
                up to the playhead, so nothing later in the race is on this machine.
              </p>
            )}
          </div>
        )}

        <div className="rail-section">
          {snapshot ? (
            <RaceCommentary snapshot={snapshot} activeModel={inRaceModelId}
              mode="simulatedLive" raceId={raceId} layout="paged"
              why={whyLap === lap && explained?.plain?.length
                ? { lap: explained.lap, driver: explainedCode, lines: explained.plain }
                : null} />
          ) : (
            <div className="commentary paged">
              <div className="track-head"><b>Commentary</b></div>
              <article className="feed-row">
                <span className="feed-lap">GRID</span>
                <p>{preRace?.drivers?.length
                  ? `${preRace.drivers.slice().sort((a, b) => a.grid - b.grid).slice(0, 3).map((d) => d.code).join(', ')} start at the front. ${preRace.drivers[0].code} is the favourite at ${(preRace.drivers[0].winProbability * 100).toFixed(0)}%.`
                  : 'The field is forming on the grid.'}</p>
              </article>
            </div>
          )}
        </div>

        {/* `data-lap` is the lap the chat will put in the agent's context - the snapshot's, which can
            trail the counter by a request. Tests wait on it rather than on the counter. */}
        <section className="rail-section rail-chat" aria-label="Race Agent" data-lap={snapshot?.lap ?? 0}>
          <div className="agent-panel-head">
            <span className="agent-glyph" aria-hidden="true">AI</span>
            <b>Ask the Race Agent</b>
            <span>{snapshot ? `Answers from laps ${firstAvailableLap}–${lap} only — never past the playhead` : 'Opens after the first lap'}</span>
          </div>
          <div className="agent-panel-body">
            {snapshot ? (
              <RaceChat snapshot={snapshot} activeModel={inRaceModelId}
                mode="simulatedLive" raceId={raceId} suggestions={suggestions} inputRef={chatInput}
                empty="Ask why a number moved, who can still win, or what a strategy means." />
            ) : (
              <p className="small muted">Press Play. Once the first lap is scored, ask anything about the race so far.</p>
            )}
          </div>
        </section>
      </aside>
    </div>

    <footer className="ws-drawers">
      {[['race', 'Whole race'], ['timing', 'Full timing']].map(([key, label]) => (
        <button key={key} type="button" aria-expanded={drawer === key} onClick={() => setDrawer(drawer === key ? null : key)}>
          {label}<span aria-hidden="true">{drawer === key ? '▾' : '▴'}</span>
        </button>
      ))}
      <span className="ws-foot"><AdvancedToggle /></span>
      <span className="ws-foot ws-foot-note">Historical replay · not betting advice</span>
    </footer>

    {drawer && (
      <div className={`ws-sheet${drawer === 'race' ? ' tall' : ''}`} role="dialog" aria-label={drawer === 'race' ? 'Whole race' : 'Full timing'}>
        <div className="ws-sheet-head">
          <b>{drawer === 'race' ? `Whole race · ${metric === 'win' ? 'win' : 'win'} probability, every car, every lap played` : `Full timing · lap ${lap || '—'}`}</b>
          <button className="btn small" type="button" onClick={() => setDrawer(null)}>Close ✕</button>
        </div>
        {drawer === 'race' && (
          <RaceGrid laps={laps} total={maxLap} model={activeShort} selectedId={whyDriverId} viewLap={whyLap} colours={colours}
            onPick={(driverId, picked) => { setSelected(driverId); setInspect(picked === lap ? null : picked); setDrawer(null) }} />
        )}
        {drawer === 'timing' && (snapshot
          ? <TimingTower drivers={snapshot.drivers} lap={lap} selectedId={selected} onSelect={setSelected}
              showOutlook={advanced && hasDynamics} />
          : <div className="empty">Timing starts with the first completed lap.</div>)}
      </div>
    )}
  </div>
}

// Why the reasons panel has nothing in it, said from what the server actually answered rather
// than from a guess: a race whose pack was never published, a lap the pack does not cover, and a
// request that broke are different things to do something about.
function explainReason(results) {
  const errors = results.map(([, , error]) => error).filter(Boolean)
  if (!errors.length) return 'None of the models produced a sentence for this lap.'
  if (errors.every((error) => error.status === 503)) {
    return 'No explanation pack has been published for this race yet, so there are no per-lap '
      + 'reasons to show. The probabilities are unaffected — they come from the models '
      + 'themselves, not from the pack.'
  }
  if (errors.every((error) => error.status === 404)) {
    return 'The pack for this race has nothing at this lap for the car shown. A lap is explained '
      + 'by how it differs from the lap before, so a session’s first settled lap has nothing '
      + 'to have moved from.'
  }
  return `The explanations could not be loaded: ${errors[0].message}`
}

// The replay artifacts are named by model id; the snapshot payload and the chart speak the short
// names the live path uses. One translation, in one place.
function shortName(modelId) {
  const match = /^inrace-([a-z]+)-/.exec(modelId || '')
  return match ? match[1] : modelId
}
