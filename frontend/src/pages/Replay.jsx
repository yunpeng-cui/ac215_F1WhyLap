import { useEffect, useMemo, useRef, useState } from 'react'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { Card, DriverTag, Loading, Notice, pct } from '../components/ui.jsx'

// One driver's win or podium probability up to the current lap (SVG line chart, no chart library)
function HistoryChart({ history, metric }) {
  if (!history.length) return <div className="empty">Select a driver to load revealed history.</div>
  const width = 720, height = 240, left = 42, right = 16, top = 16, bottom = 30
  const lastLap = Math.max(...history.map((item) => item.lap), 1)
  const x = (value) => left + (value / lastLap) * (width - left - right)
  const y = (value) => top + (1 - value) * (height - top - bottom)
  const key = metric === 'win' ? 'winProbability' : 'podiumProbability'
  const points = history.map((item) => `${x(item.lap)},${y(item[key])}`).join(' ')
  const previousPoint = history.at(-2)
  const latestPoint = history.at(-1)
  return <svg viewBox={`0 0 ${width} ${height}`} className="chart replay-chart" role="img" aria-label={`${metric} probability through lap ${lastLap}`}>
    {[0, .25, .5, .75, 1].map((tick) => <g key={tick}><line x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} className="grid" /><text x={left - 6} y={y(tick) + 4} textAnchor="end" className="axis">{tick * 100}%</text></g>)}
    <polyline points={points} fill="none" stroke="var(--accent)" strokeWidth="3" strokeLinejoin="round" />
    {previousPoint && latestPoint && <line className="latest-segment" x1={x(previousPoint.lap)} y1={y(previousPoint[key])} x2={x(latestPoint.lap)} y2={y(latestPoint[key])} />}
    {history.map((item, index) => <circle className={index === history.length - 1 ? 'latest-point' : ''} key={item.lap} cx={x(item.lap)} cy={y(item[key])} r={index === history.length - 1 ? 5 : 2.5} fill={index === history.length - 1 ? 'var(--highlight)' : 'var(--accent)'} />)}
    <text x={width / 2} y={height - 6} textAnchor="middle" className="axis">Revealed history through lap {lastLap}</text>
  </svg>
}

// Race Replay: step through laps, show the timing tower and how probabilities move. Never shows future laps
export default function Replay() {
  const { races, race, raceId, changeRace, inRaceModelId, driverId, setDriverId, lap, setLap, playbackSpeed, setPlaybackSpeed } = useApp()
  const [manifest, setManifest] = useState(null)
  const [snapshot, setSnapshot] = useState(null)
  const [history, setHistory] = useState([])
  const [metric, setMetric] = useState('win')
  const [playing, setPlaying] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  // requestId ignores out-of-order responses; the caches avoid refetching laps already seen
  const requestId = useRef(0)
  const snapshotCache = useRef(new Map())
  const historyCache = useRef(new Map())

  // New race: reset everything, then load the list of available laps
  useEffect(() => {
    setPlaying(false); setManifest(null); setSnapshot(null); setHistory([]); setError('')
    snapshotCache.current.clear(); historyCache.current.clear()
    if (!raceId) return
    const controller = new AbortController()
    api.lapManifest(raceId, inRaceModelId, { signal: controller.signal })
      .then((value) => { setManifest(value); setLap(value.firstAvailableLap) })
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [raceId, inRaceModelId, setLap])

  // Load the current lap's snapshot (cache first), then prefetch the next lap so playback stays smooth
  useEffect(() => {
    if (!manifest || !manifest.availableLaps.includes(lap)) return
    const cacheKey = `${raceId}:${lap}`
    const cached = snapshotCache.current.get(cacheKey)
    if (cached) {
      setSnapshot(cached); setLoading(false)
      setDriverId((currentDriver) => cached.drivers.some((driver) => driver.driverId === currentDriver) ? currentDriver : cached.drivers[0]?.driverId || '')
      const index = manifest.availableLaps.indexOf(lap)
      const nextLap = manifest.availableLaps[index + 1]
      if (nextLap != null && !snapshotCache.current.has(`${raceId}:${nextLap}`)) {
        api.lap(raceId, nextLap, inRaceModelId).then((next) => snapshotCache.current.set(`${raceId}:${nextLap}`, next)).catch(() => {})
      }
      return
    }
    const controller = new AbortController()
    const currentRequest = ++requestId.current
    setLoading(true); setError('')
    api.lap(raceId, lap, inRaceModelId, { signal: controller.signal })
      .then((value) => {
        snapshotCache.current.set(cacheKey, value)
        if (currentRequest !== requestId.current) return
        setSnapshot(value)
        setDriverId((currentDriver) => value.drivers.some((driver) => driver.driverId === currentDriver) ? currentDriver : value.drivers[0]?.driverId || '')
        const index = manifest.availableLaps.indexOf(lap)
        const nextLap = manifest.availableLaps[index + 1]
        if (nextLap != null && !snapshotCache.current.has(`${raceId}:${nextLap}`)) {
          api.lap(raceId, nextLap, inRaceModelId).then((next) => snapshotCache.current.set(`${raceId}:${nextLap}`, next)).catch(() => {})
        }
      })
      .catch((requestError) => {
        if (requestError.name !== 'AbortError' && currentRequest === requestId.current) { setPlaying(false); setError(requestError.message) }
      })
      .finally(() => currentRequest === requestId.current && setLoading(false))
    return () => controller.abort()
  }, [manifest, raceId, lap, inRaceModelId, setDriverId])

  // Load the selected driver's probability history up to this lap
  useEffect(() => {
    if (!driverId || !snapshot) return
    const cacheKey = `${raceId}:${driverId}:${lap}`
    const cached = historyCache.current.get(cacheKey)
    if (cached) { setHistory(cached); return }
    const controller = new AbortController()
    api.history(raceId, driverId, lap, inRaceModelId, { signal: controller.signal })
      .then((value) => { historyCache.current.set(cacheKey, value.history); setHistory(value.history) })
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [raceId, driverId, lap, inRaceModelId, snapshot])

  // Playback: move one lap forward every 1 s / speed; stop at the last lap
  useEffect(() => {
    if (!playing || !manifest) return
    const index = manifest.availableLaps.indexOf(lap)
    if (index < 0 || index >= manifest.availableLaps.length - 1) { setPlaying(false); return }
    const timer = setTimeout(() => setLap(manifest.availableLaps[index + 1]), 1000 / playbackSpeed)
    return () => clearTimeout(timer)
  }, [playing, manifest, lap, playbackSpeed, setLap])

  // Values for the view: selected driver row and the change in win probability since the previous lap
  const currentIndex = manifest?.availableLaps.indexOf(lap) ?? -1
  const selected = useMemo(() => snapshot?.drivers.find((driver) => driver.driverId === driverId), [snapshot, driverId])
  const previous = history.length > 1 ? history[history.length - 2] : null
  const current = history.at(-1)
  const delta = previous && current ? current.winProbability - previous.winProbability : null

  return <div className="stack">
    <div className="page-head"><h1>Race Replay</h1><div className="status-pills"><span className="pill">{loading ? `Buffering lap ${lap}` : 'Ready'}</span><span className="pill">Historical</span></div></div>
    <div className="workflow-controls">
      <section className="workflow-step"><span className="workflow-number">1</span><div><b>Select race</b><select value={raceId} onChange={(event) => changeRace(event.target.value)} disabled={!races.length}>{!races.length && <option>Loading races…</option>}{races.map((item) => <option key={item.raceId} value={item.raceId} disabled={!item.capabilities.replay}>{item.season} R{item.round} · {item.name}{item.capabilities.replay ? '' : ' · unavailable'}</option>)}</select></div></section>
      <section className="workflow-step"><span className="workflow-number">2</span><div><b>Control playback</b>{manifest && <div className="transport-row"><button className="btn" onClick={() => { setPlaying(false); setLap(manifest.firstAvailableLap) }}>Reset</button><button className="btn" disabled={currentIndex <= 0} onClick={() => { setPlaying(false); setLap(manifest.availableLaps[currentIndex - 1]) }}>Previous</button><button className="btn primary play" onClick={() => setPlaying((value) => !value)}>{playing ? 'Pause' : 'Play'}</button><button className="btn" disabled={currentIndex >= manifest.availableLaps.length - 1} onClick={() => { setPlaying(false); setLap(manifest.availableLaps[currentIndex + 1]) }}>Next</button><div className="lap-counter"><span>Lap</span><b>{lap}</b></div><input className="slider" type="range" min="0" max={manifest.availableLaps.length - 1} value={Math.max(0, currentIndex)} onChange={(event) => { setPlaying(false); setLap(manifest.availableLaps[Number(event.target.value)]) }} aria-label="Replay lap" /><select value={playbackSpeed} onChange={(event) => setPlaybackSpeed(Number(event.target.value))} aria-label="Playback speed"><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select></div>}</div></section>
    </div>
    {!race?.capabilities.replay && <Notice kind="warning"><b>Replay unavailable for this race.</b> Install the exported in-race <code>predictions.parquet</code>. No mock probabilities are substituted.</Notice>}
    {error && <Notice kind="error">{error}</Notice>}
    {!manifest && !error && race?.capabilities.replay && <Loading label="Loading lap manifest…" />}
    {/* Left: timing tower for this lap. Right: selected driver's probability chart */}
    {manifest && <>
      {snapshot && <div className={`grid-2-1 replay-snapshot ${loading ? 'updating' : ''}`}>
        <Card title="Timing tower" right={<span className="small muted">{loading ? 'Preparing next frame…' : `Lap ${lap} snapshot`}</span>}><div className="table-scroll"><table className="table tight replay-table"><thead><tr><th>P</th><th>Driver</th><th>Gap</th><th>Tyre</th><th>Stops</th><th>Win probability</th><th>Podium probability</th></tr></thead><tbody>{snapshot.drivers.map((driver) => <tr key={driver.driverId} className={driver.driverId === driverId ? 'sel' : ''} onClick={() => setDriverId(driver.driverId)}><td>{driver.position}</td><td><DriverTag code={driver.code} team={driver.team} /></td><td>{driver.position === 1 ? 'Leader' : driver.gapToLeader == null ? '—' : `+${Number(driver.gapToLeader).toFixed(3)}s`}</td><td>{driver.compound || 'UNKNOWN'} {driver.tyreLife == null ? '' : `· ${driver.tyreLife}`}</td><td>{driver.stops ?? '—'}</td><td className="prob-value">{pct(driver.winProbability)}</td><td className="prob-value">{pct(driver.podiumProbability)}</td></tr>)}</tbody></table></div></Card>
        <div className="stack"><Card title={`${selected?.code || 'Driver'} probability`} right={<div className="seg small" aria-label="Select probability chart"><button className={metric === 'win' ? 'on' : ''} onClick={() => setMetric('win')}>Win probability</button><button className={metric === 'podium' ? 'on' : ''} onClick={() => setMetric('podium')}>Podium probability</button></div>}><HistoryChart history={history} metric={metric} /></Card><Card title="Latest change">{delta == null ? <span className="muted small">No adjacent earlier snapshot.</span> : <><b className={delta >= 0 ? 'pos-t' : 'neg-t'}>{delta >= 0 ? '+' : ''}{(delta * 100).toFixed(1)} percentage points</b><p className="small muted">Descriptive probability delta from the previous available snapshot; not a causal explanation.</p></>}</Card></div>
      </div>}
    </>}
  </div>
}
