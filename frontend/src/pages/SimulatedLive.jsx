import { useCallback, useEffect, useMemo, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { Card, Loading, Notice } from '../components/ui.jsx'
import TimingTower from '../components/TimingTower.jsx'
import ProbabilityChart from '../components/ProbabilityChart.jsx'
import ModelSwitch, { modelName } from '../components/ModelSwitch.jsx'
import Explanations from '../components/Explanations.jsx'
import RaceCommentary from '../components/RaceCommentary.jsx'
import TrackMap from '../components/TrackMap.jsx'
import RunningOrder from '../components/RunningOrder.jsx'
import DriverCard from '../components/DriverCard.jsx'
import RaceChat from '../components/RaceChat.jsx'
import { ProgressBuffer, lapCrossings, clock } from '../data/replay.js'
import StartLights from '../components/StartLights.jsx'
import { explainable } from '../data/mlFamiliarity.js'

// How fast race time runs against wall-clock time. A Mexico lap is about 80 seconds, so 4x puts
// a lap on screen every 20 seconds - fast enough to watch, slow enough to read the commentary.
// Labelled as what it is: a multiple of real race time, not an invented "lap pace".
const SPEEDS = [1, 2, 4, 8]
// Seconds of race time to keep fetched ahead of the playhead, so the cars never run out of road.
const LOOKAHEAD_S = 180

/**
 * A finished race, played forward one lap at a time, with the live page's commentary and chat.
 *
 * It exists because the live path can only be exercised when a session happens to be running,
 * and because the thing worth demonstrating - the models disagreeing, and explaining themselves
 * as a race develops - is easier to see on a race whose shape is already interesting.
 *
 * What it is NOT is a second replay. There is no scrubber and no jumping: the point is that the
 * page only ever knows what it would have known at this lap, which is also what makes the agent
 * honest here. Everything the agent is allowed to read is gated on the lap counter below, in the
 * API's tool layer - including the real live session, which is refused outright because it is a
 * different race and answering from it would be confidently wrong.
 *
 * The components are the live page's. The clock is the only thing this file adds.
 */
export default function SimulatedLive() {
  const { races, raceId, changeRace, inRaceModelId, setInRaceModelId } = useApp()
  const [models, setModels] = useState([])
  // Zero means the field is still on the grid. A lap snapshot becomes visible only after that
  // lap has actually been completed by the race clock.
  const [lap, setLap] = useState(0)
  const [firstAvailableLap, setFirstAvailableLap] = useState(1)
  const [maxLap, setMaxLap] = useState(0)
  const [playing, setPlaying] = useState(false)
  const [speed, setSpeed] = useState(SPEEDS[0])
  const [snapshot, setSnapshot] = useState(null)
  const [preRace, setPreRace] = useState(null)
  const [laps, setLaps] = useState([])
  const [explanations, setExplanations] = useState({})
  const [explainNote, setExplainNote] = useState('')
  const [error, setError] = useState('')
  const history = useRef([])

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
        // agent - it is stepped by lap instead of animated, and the option says so. Requiring a
        // track here made a missing artifact look like a missing race: 2024 round 22 has
        // predictions and explanations and simply never had its track built.
        setPlayable((lists[0] || []).filter((item) => shared.has(item.raceId)))
      })
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => controller.abort()
  }, [comparable])

  // Move to a fully supported session if the app-wide race selector currently names a race that
  // has no continuous track artifact. Prefer an explanation pack, but do not require one:
  // deterministic commentary and the gated Agent still work from the lap snapshots.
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
    api.prerace(raceId, 'expanded', { signal: controller.signal })
      .then(setPreRace)
      .catch((e) => { if (e.name !== 'AbortError') setPreRace(null) })
    return () => controller.abort()
  }, [raceId])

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
      })
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => controller.abort()
  }, [raceId, comparable])

  // Changing race restarts the session from lap 1 and throws away everything the old one said.
  // Carrying a chart or a commentary feed across races would put one race's words beside
  // another's numbers, which is the same failure the replay panel guards against.
  useEffect(() => {
    setLap(0)
    setPlaying(false)
    setSnapshot(null)
    setLaps([])
    setExplanations({})
    setSelected('')
    setHovered(null)
    setOrder([])
    history.current = []
  }, [raceId])

  // ---------- the track, and the clock that drives everything ----------
  //
  // Race time is the primary clock and the lap counter is derived from it, rather than the other
  // way round. That is how a race actually reads - the cars move continuously and the lap ticks
  // over when somebody crosses the line - and it is the only ordering that lets the track
  // animation and the lap number come from one source instead of being kept in step by hand.

  const [track, setTrack] = useState(null)
  const [buffered, setBuffered] = useState(0)
  const [selected, setSelected] = useState('')
  const [hovered, setHovered] = useState(null)
  const buffer = useRef(null)
  const nowRef = useRef(0)

  useEffect(() => {
    setTrack(null)
    buffer.current = null
    setBuffered(0)
    nowRef.current = 0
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

  // Keep the road ahead fetched. Only ever up to where the playhead has reached plus a margin,
  // which is what keeps this honest: the page is never holding positions from later in the race.
  useEffect(() => {
    if (!track || !buffer.current) return undefined
    // `buffered` is read off the buffer on every tick rather than set from the fetch's promise.
    // The race can change while a fetch is in flight - the page moves itself to a race these
    // models cover - and then the promise resolves against a buffer that has been replaced, so
    // the count it reported was for something that no longer existed and the map stayed empty.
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
      if (current && current.loaded > 0) {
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
  // Bumped by `seek`, consumed by the lap effect below. They are separate because the lap is
  // derived from the clock on a timer: a seek cannot set the lap directly, it can only say that
  // the next derivation must start from the clock rather than from the lap already on screen.
  const seekSerial = useRef(0)
  const appliedSeek = useRef(0)

  useEffect(() => {
    if (!track || !crossings.length) return
    // `crossings` contains completion times: zero crossings means pre-start/lap 1 in progress,
    // not a completed lap-1 snapshot. The previous +1 exposed L1 before lights out.
    const reached = crossings.filter((t) => t <= nowRef.current).length
    const seeked = seekSerial.current !== appliedSeek.current
    if (seeked) appliedSeek.current = seekSerial.current
    setLap((current) => {
      const available = reached >= firstAvailableLap ? reached : 0
      // While playing the lap never goes backwards even if `crossings` briefly shortens - it is
      // recomputed whenever the buffer grows, and a counter that ticked back down because a
      // fetch was in flight would be a bug on screen. A seek is the one case where moving
      // backwards is exactly what was asked for, so it re-bases on the clock instead.
      const base = seeked ? available : Math.max(current, available)
      const next = Math.min(base, maxLap || available)
      if (next >= (maxLap || next) && playing && !seeked) setPlaying(false)
      return next
    })
  }, [uiTick, crossings, maxLap, playing, track, firstAvailableLap])

  // Move the playhead, including forwards. What the page may hold is decided by what a response
  // contains, not by where the playhead sits - the discipline ADR-002 actually asks for, and the
  // reasoning Replay's own `seek` has always carried. Every request stays bounded by the lap
  // reached, and the gate that keeps the agent honest lives in the API driven by that same lap,
  // so it follows the playhead rather than being escaped by it.
  const seek = useCallback((seconds) => {
    if (!track) return
    const target = Math.max(0, Math.min(seconds, track.durationS ?? 0))
    nowRef.current = target
    seekSerial.current += 1
    setUiTick((n) => n + 1)
    buffer.current?.ensure(target)
      .then(() => buffer.current && setBuffered(buffer.current.loaded))
      .catch(() => {})
  }, [track])

  // One lap, from every release model, assembled into the shape the live page's components read.
  // Each model is a separate request because each has its own exported predictions; they are the
  // same lap of the same race, so merging them is a join on driver id and nothing more.
  useEffect(() => {
    if (!raceId || !lap || !comparable.length) return undefined
    const controller = new AbortController()
    Promise.all(comparable.map((id) => api.lap(raceId, lap, id, { signal: controller.signal })
      .then((value) => [id, value])
      .catch((e) => { if (e.name === 'AbortError') throw e; return [id, null] })))
      .then((pairs) => {
        const found = pairs.filter(([, v]) => v)
        if (!found.length) return
        const primary = found.find(([id]) => id === inRaceModelId) || found[0]
        const byModel = new Map(found.map(([id, v]) => [id, new Map(v.drivers.map((d) => [d.driverId, d]))]))
        const drivers = primary[1].drivers
          .slice()
          .sort((a, b) => (a.position ?? 99) - (b.position ?? 99))
          .map((d, index) => ({
            ...d,
            order: index + 1,
            lap,
            lapsDown: 0,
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
  }, [raceId, lap, comparable, inRaceModelId, race?.name, maxLap])

  // Fill in the laps a jump skipped over.
  //
  // Playing forward appends one lap at a time, so the curve is complete by construction. Jumping
  // from lap 5 to lap 40 leaves two points in `history`, and the chart would draw one straight
  // segment across a third of the race as though nothing happened in between - a line no model
  // produced, which is the same objection that makes this a step chart in the first place.
  //
  // Only the five cars the chart draws are fetched, and only when the laps on hand are not
  // already contiguous up to the playhead, so an ordinary lap-by-lap advance costs nothing.
  useEffect(() => {
    if (!snapshot || !lap || !comparable.length) return undefined
    const played = history.current.map((row) => row.lap)
    const contiguous = played.every((value, index) => index === 0 || value === played[index - 1] + 1)
    if (contiguous && played.at(-1) === lap) return undefined
    const top = snapshot.drivers.slice()
      .sort((a, b) => (b.winProbability ?? 0) - (a.winProbability ?? 0)).slice(0, 5)
    if (!top.length) return undefined
    const primary = comparable.includes(inRaceModelId) ? inRaceModelId : comparable[0]
    const controller = new AbortController()
    Promise.all(top.flatMap((driver) => comparable.map((modelId) =>
      api.history(raceId, driver.driverId, lap, modelId, { signal: controller.signal })
        .then((value) => [driver, modelId, value.history || []])
        .catch((e) => { if (e.name === 'AbortError') throw e; return [driver, modelId, []] }))))
      .then((results) => {
        const byLap = new Map()
        results.forEach(([driver, modelId, points]) => {
          points.forEach((point) => {
            if (!byLap.has(point.lap)) byLap.set(point.lap, new Map())
            const cars = byLap.get(point.lap)
            if (!cars.has(driver.driverId)) {
              cars.set(driver.driverId, {
                ...driver, lap: point.lap, winProbabilityBy: {}, podiumProbabilityBy: {},
              })
            }
            const row = cars.get(driver.driverId)
            row.winProbabilityBy[shortName(modelId)] = point.winProbability
            row.podiumProbabilityBy[shortName(modelId)] = point.podiumProbability
            if (modelId === primary) {
              row.winProbability = point.winProbability
              row.podiumProbability = point.podiumProbability
            }
          })
        })
        if (!byLap.size) return
        history.current = [...byLap.entries()]
          .filter(([value]) => value <= lap)
          .sort((a, b) => a[0] - b[0])
          .map(([value, cars]) => ({ lap: value, drivers: [...cars.values()] }))
        setLaps(history.current)
      })
      .catch(() => { /* the played laps already on screen stand */ })
    return () => controller.abort()
  }, [snapshot, lap, raceId, comparable, inRaceModelId])

  // The reasons, for whichever car the selected model currently rates highest.
  const favourite = snapshot?.drivers?.slice().sort(
    (a, b) => (b.winProbability ?? 0) - (a.winProbability ?? 0),
  )[0]
  useEffect(() => {
    setExplanations({})
    setExplainNote('')
    if (!raceId || !lap || !favourite?.driverId || !comparable.length) return undefined
    const controller = new AbortController()
    Promise.all(explainable(comparable, race).map((id) => api.raceExplanation(raceId, lap, favourite.driverId, id, { signal: controller.signal })
      .then((value) => [shortName(id), value, null])
      .catch((e) => { if (e.name === 'AbortError') throw e; return [shortName(id), null, e] })))
      .then((results) => {
        const withLines = results.filter(([, v]) => v?.lines?.length)
        setExplanations(Object.fromEntries(withLines.map(([id, value]) => [id, value])))
        // Why the panel is empty, kept rather than discarded. Every one of these requests used to
        // fail into a bare `null`, which left the panel with nothing to say and a hard-coded
        // guess standing in for the reason.
        setExplainNote(withLines.length ? '' : explainReason(results))
      })
      .catch(() => {})
    return () => controller.abort()
  }, [raceId, lap, favourite?.driverId, comparable, race])

  // Who and which lap the explanation on screen is actually about, from the response itself. The
  // favourite can change between the request and the answer, and a label taken from the current
  // snapshot then names a different car from the one the sentences describe.
  const explained = explanations[shortName(inRaceModelId)] || Object.values(explanations)[0]
  const explainedCode = snapshot?.drivers?.find((d) => d.driverId === explained?.driverId)?.code

  const series = useMemo(() => {
    if (!laps.length || !snapshot) return []
    const latest = laps.at(-1).drivers
    const top = latest.slice().sort((a, b) => (b.winProbability ?? 0) - (a.winProbability ?? 0)).slice(0, 5)
    return top.map((driver, index) => {
      const rows = laps.map((row) => ({ lap: row.lap, car: row.drivers.find((d) => d.driverId === driver.driverId) }))
        .filter((row) => row.car)
      return {
        driverId: driver.driverId,
        code: driver.code,
        colour: FALLBACK_COLOURS[index % FALLBACK_COLOURS.length],
        laps: rows.map((r) => r.lap),
        win: rows.map((r) => r.car.winProbability ?? 0),
        podium: rows.map((r) => r.car.podiumProbability ?? 0),
        winBy: Object.fromEntries((snapshot.models || []).map((m) => [m, rows.map((r) => r.car.winProbabilityBy?.[m] ?? 0)])),
        podiumBy: Object.fromEntries((snapshot.models || []).map((m) => [m, rows.map((r) => r.car.podiumProbabilityBy?.[m] ?? 0)])),
      }
    })
  }, [laps, snapshot])

  // The start sequence runs when the viewer starts the race from its first lap, and at no other
  // time. Not on load, not when the model changes, not when they step through laps, and once per
  // race - `startedRace` is the race it has already run for.
  const [lights, setLights] = useState(false)
  const [startedRace, setStartedRace] = useState('')
  const play = useCallback(() => {
    const starting = !playing
    if (starting && lap === 0 && startedRace !== raceId) {
      setStartedRace(raceId)
      setLights(true)
      // The clock does not start here. It starts when the lights go out, in `onDone` below.
      // Starting it on the click instead put the race six seconds ahead of its own start
      // sequence: by the time the fifth light came on the cars had already been running, so
      // the moment the lights and the tone were marking had nothing to do with the race.
      return
    }
    setPlaying(starting)
  }, [playing, lap, startedRace, raceId])

  // Read during render rather than mirrored into state: `uiTick` is what re-renders, and keeping
  // the playhead itself in state would re-render the track map four times a second for nothing.
  const elapsed = nowRef.current
  const [order, setOrder] = useState([])
  const activeShort = shortName(inRaceModelId)
  const step = useCallback((by) => setLap((current) => {
    if (!maxLap) return current
    return Math.min(Math.max(firstAvailableLap, current + by), maxLap)
  }), [maxLap, firstAvailableLap])
  const selectByCar = useCallback((car) => {
    const row = snapshot?.drivers.find((driver) => driver.code === car.code)
    if (row) setSelected(row.driverId)
  }, [snapshot])
  const selectedNumber = track && snapshot
    ? track.drivers.find((driver) => driver.code === snapshot.drivers.find((row) => row.driverId === selected)?.code)?.driverNumber
    : null
  const shownDriver = hovered
    || (track && selectedNumber ? track.drivers.find((driver) => driver.driverNumber === selectedNumber) : null)
  const shownRow = snapshot?.drivers.find((driver) => driver.code === shownDriver?.code) || null
  const shownOrder = order.find((car) => car.driverNumber === shownDriver?.driverNumber) || null
  const leaderOnTrack = order[0] || null
  const displayOrder = useMemo(() => {
    const current = new Map((snapshot?.drivers || []).map((driver) => [driver.code, driver]))
    const previous = new Map((history.current.at(-2)?.drivers || []).map((driver) => [driver.code, driver]))
    const before = new Map((preRace?.drivers || []).map((driver) => [driver.code, driver]))
    return order.map((car) => {
      const now = current.get(car.code)
      const earlier = previous.get(car.code)
      const forecast = before.get(car.code)
      const probability = now?.winProbability ?? (!lap ? forecast?.winProbability : null)
      return {
        ...car,
        winProbability: probability ?? null,
        winDelta: now?.winProbability != null && earlier?.winProbability != null
          ? now.winProbability - earlier.winProbability
          : null,
      }
    })
  }, [order, snapshot, preRace, lap])

  if (!races.length) return <Loading label="Loading races…" />

  const durationS = track?.durationS ?? 0
  const bufferedS = buffered / (track?.sampleHz || 4)

  // The rail's top five. With a track the order is read off the animation - distance actually
  // travelled, the only thing that can order cars between timing lines. Without one there is no
  // animation to read, so the lap snapshot's own classification stands in.
  const railOrder = displayOrder.length ? displayOrder : (snapshot?.drivers || []).slice()
    .sort((a, b) => (a.position ?? 99) - (b.position ?? 99))
    .slice(0, 5)
    .map((driver, index) => ({
      driverNumber: driver.driverNumber ?? driver.number ?? driver.driverId,
      position: driver.position ?? index + 1,
      code: driver.code,
      team: driver.team,
      colour: driver.colour || FALLBACK_COLOURS[index % FALLBACK_COLOURS.length],
      winProbability: driver.winProbability ?? null,
      winDelta: null,
      lap,
    }))

  return <div className="stack live-page replay-page">
    <div className="page-head">
      <div>
        <div className="eyebrow">Race Replay</div>
        <h1>A finished race, as it unfolded</h1>
        <p className="lead">
          The live page's commentary and models, driven by a race that has already happened. The
          page shows one lap at a time and the agent is held to that same lap, so neither knows
          anything past the playhead — wherever on the progress bar you put it.
        </p>
      </div>
      <span className="pill rehearsal">Replay</span>
    </div>

    <Notice kind="warning">
      <b>This is a recording of {race?.name || raceId}, not a live session.</b> The race finished
      long ago and the result is known; what is on screen is {lap
        ? <>the state at lap {lap} and the models' beliefs at that lap</>
        : <>the starting field before any completed-lap prediction is revealed</>}. If you want
      the session that is actually running now, the
      {' '}<Link to="/live">Live page</Link> is the one that follows it.
    </Notice>

    <Card title="Session" right={<span className="small muted">{maxLap ? `${maxLap} laps` : '—'}</span>}>
      <div className="sim-controls">
        <label>
          <span className="small muted">Race</span>
          {/* Season and round, as the Replay selector already shows them. Without them this is
              two dozen Grands Prix with no way to tell the years apart, and the same circuit
              appears once per season under one name. */}
          <select value={raceId} onChange={(event) => changeRace(event.target.value)}>
            {playable.map((item) => (
              <option key={item.raceId} value={item.raceId}>
                {item.season} R{item.round} · {item.name}
                {item.capabilities?.track ? '' : ' · lap steps only'}
              </option>
            ))}
          </select>
        </label>
        {/* Disabled through the start sequence: the race has not begun yet, so there is nothing
            to pause, and a second click would restart the lights on top of themselves. */}
        <button className="btn primary" onClick={play} disabled={!maxLap || lights}>
          {lights ? 'Lights…' : playing ? 'Pause' : 'Play'}
        </button>
        <button className="btn" onClick={() => step(1)} disabled={!maxLap || lap >= maxLap}>Next lap</button>
        <div className="seg small" aria-label="Playback speed">
          {SPEEDS.map((value) => (
            <button key={value} className={speed === value ? 'on' : ''} onClick={() => setSpeed(value)}>{value}×</button>
          ))}
        </div>
        <span className="small muted">
          {lap ? <>Lap <b>{lap}</b>{maxLap ? ` / ${maxLap}` : ''}</> : <b>Pre-start</b>}
          {track ? <> · {clock(Math.round(elapsed))} into the race at {speed}× real time</> : ' · stepped by lap (no track artifact)'}
        </span>
      </div>

      {/* The progress bar. Moving it is seeking, forwards included: jumping to a lap reveals that
          lap and nothing past it, exactly as playing to it would, because the bound is what each
          response carries rather than how the playhead got there. */}
      {track ? (
        <div className="transport">
          <button className="btn" onClick={() => { setPlaying(false); seek(0) }}>Reset</button>
          <button className="btn" onClick={() => { setPlaying(false); seek(elapsed - 30) }}>−30s</button>
          <button className="btn" onClick={() => { setPlaying(false); seek(elapsed + 30) }}>+30s</button>
          <div className="scrub">
            {/* How much has been fetched. The playhead may go past it; cars hold their last known
                place until the gap arrives. */}
            <div className="scrub-buffer"
              style={{ width: `${Math.min(100, (bufferedS / (durationS || 1)) * 100)}%` }} />
            <input
              className="slider" type="range" min="0" step="1"
              max={Math.floor(durationS)}
              value={Math.floor(Math.min(elapsed, durationS))}
              onChange={(event) => { setPlaying(false); seek(Number(event.target.value)) }}
              aria-label="Race time"
            />
          </div>
          <span className="small muted mono">
            {clock(Math.round(elapsed))} / {clock(Math.round(durationS))}
            {elapsed > bufferedS + 0.5 ? ' · buffering…' : ''}
          </span>
        </div>
      ) : (
        <div className="transport">
          <button className="btn" onClick={() => step(-1)} disabled={lap <= firstAvailableLap}>
            Previous lap
          </button>
          <div className="scrub">
            <input
              className="slider" type="range" min={firstAvailableLap} step="1"
              max={maxLap || firstAvailableLap} value={Math.max(lap, firstAvailableLap)}
              onChange={(event) => { setPlaying(false); setLap(Number(event.target.value)) }}
              disabled={!maxLap} aria-label="Lap"
            />
          </div>
          <span className="small muted mono">lap {lap || '—'} / {maxLap || '—'}</span>
        </div>
      )}
      {comparable.length > 1 && (
        <div className="chart-controls">
          <ModelSwitch models={comparable} active={inRaceModelId} onSelect={setInRaceModelId} />
          <span className="small muted">highlighted: {modelName(inRaceModelId)}</span>
        </div>
      )}
      {error && <Notice kind="error">{error}</Notice>}
      <StartLights run={lights} onDone={() => { setLights(false); setPlaying(true) }} />
    </Card>

    {/* Two columns. What is read in sequence - the track, the curve, the reasons, the tower -
        scrolls on the left; the three panels consulted *while* reading it stay put on the right.
        They used to sit under the track, so following a race meant scrolling away from the
        running order to reach the agent and back again. */}
    <div className="replay-shell">
      <div className="replay-main">
        {track && buffer.current && (
            <div className="track-wrap">
              <div className="track-head">
                <b>On track</b>
                <span className="small muted mono">{track.circuit} · {clock(Math.round(elapsed))}</span>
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
                    <b>{lap ? `${lap} / ${maxLap}` : 'Formation'}</b>
                    <span className="rs-sep" />
                    <span className="rs-label">Running</span>
                    <b>{order.length}</b>
                  </div>
                )}
                <DriverCard
                  driver={shownDriver}
                  row={shownRow}
                  position={shownOrder?.position}
                  lap={shownOrder?.lap}
                  lapsDown={leaderOnTrack && shownOrder ? Math.max(0, leaderOnTrack.lap - shownOrder.lap) : 0}
                />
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
              />
              <p className="small muted track-caption">
                Position along the track is measured. Which side a car is drawn on is not: the
                feed does not report it. The page holds positions only up to the moment the
                playhead has reached, so nothing later in the race is on this machine to leak.
              </p>
            </div>
        )}

        {!snapshot ? (
      <Card title="Pre-race outlook" right={<span className="small muted">Expanded pre-race model</span>}>
        {preRace?.drivers?.length ? (
          <div className="prestart-grid">
            {preRace.drivers.slice(0, 5).map((driver) => (
              <div key={driver.driverId} className="prestart-driver">
                <b>{driver.code}</b><span>Grid P{driver.grid}</span>
                <strong>{(driver.winProbability * 100).toFixed(1)}%</strong><small>win</small>
              </div>
            ))}
          </div>
        ) : <div className="empty">Loading the starting grid and pre-race forecast…</div>}
        <p className="small muted track-caption">
          These values were produced before lights out. The in-race models take over after the
          first completed lap, so the two stages are not presented as one continuous model.
        </p>
      </Card>
    ) : (
      <>

        <Card title="Win probability through the race">
          <ProbabilityChart
            series={series}
            metric="win"
            models={snapshot.models}
            activeModel={activeShort}
            byModel={false}
            totalLaps={maxLap}
            throughLap={lap}
            selectedId={selected}
            onSelect={setSelected}
          />
          <p className="small muted track-caption">
            Only the laps this session has played are drawn. The axis is the full race distance,
            so the shape does not rescale as it goes.
          </p>
        </Card>

        <Card title={`Why, at lap ${lap}`}>
          <Explanations
            explanations={explanations}
            models={snapshot.models}
            active={activeShort}
            driverCode={explainedCode || favourite?.code}
            lap={lap}
            note={explainNote}
          />
        </Card>

        <TimingTower drivers={snapshot.drivers} lap={lap} selectedId={selected} onSelect={setSelected} />
      </>
    )}
      </div>

      <aside className="replay-rail">
        <div className="rail-section">
          <div className="track-head">
            <b>Running order</b>
            <span className="small muted">{track ? 'on track' : `lap ${lap || '—'}`}</span>
          </div>
          <RunningOrder order={railOrder} count={5} selectedNumber={selectedNumber}
            onSelect={selectByCar} lap={lap} />
        </div>

        <div className="rail-section">
          {snapshot ? (
            <RaceCommentary snapshot={snapshot} activeModel={inRaceModelId}
              mode="simulatedLive" raceId={raceId} layout="paged"
              why={explained?.plain?.length
                ? { lap: explained.lap, driver: explainedCode, lines: explained.plain }
                : null} />
          ) : (
            <div className="commentary paged">
              <div className="track-head"><b>Commentary</b><span className="small muted">pre-race</span></div>
              <article className="feed-row">
                <span className="feed-lap">GRID</span>
                <p>{preRace?.drivers?.length
                  ? `${preRace.drivers.slice().sort((a, b) => a.grid - b.grid).slice(0, 3).map((d) => d.code).join(', ')} start at the front. The expanded pre-race model gives ${preRace.drivers[0].code} the highest win probability at ${(preRace.drivers[0].winProbability * 100).toFixed(1)}%.`
                  : 'The field is forming on the grid. Pre-race probabilities are loading.'}</p>
              </article>
            </div>
          )}
        </div>

        <div className="rail-section rail-chat">
          <div className="track-head">
            <b>Race Agent</b>
            <span className="small muted">through lap {lap || '—'}</span>
          </div>
          {snapshot ? (
            <RaceChat snapshot={snapshot} activeModel={inRaceModelId}
              mode="simulatedLive" raceId={raceId} />
          ) : (
            <p className="small muted">
              The agent answers from the lap on screen, so it waits for the first scored lap.
            </p>
          )}
        </div>
      </aside>
    </div>
  </div>
}

// Why the reasons panel has nothing in it, said from what the server actually answered rather
// than from a guess. The three cases are genuinely different things to do something about: a race
// whose pack was never published, a lap the pack does not cover, and a request that broke.
function explainReason(results) {
  const errors = results.map(([, , error]) => error).filter(Boolean)
  if (!errors.length) return 'None of the models produced a sentence for this lap.'
  if (errors.every((error) => error.status === 503)) {
    return 'No explanation pack has been published for this race yet, so there are no per-lap '
      + 'reasons to show. The probabilities above are unaffected — they come from the models '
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

const FALLBACK_COLOURS = ['#e8453c', '#2f6fde', '#f0a202', '#1f9d61', '#9b5de5', '#00a7b5']
