import { useEffect, useMemo, useRef, useState } from 'react'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { Card, DriverTag, Loading, Notice, pct } from '../components/ui.jsx'

function HistoryChart({ history, metric }) {
  if (!history.length) return <div className="empty">Select a driver to load revealed history.</div>
  const width = 720, height = 240, left = 42, right = 16, top = 16, bottom = 30
  const lastLap = Math.max(...history.map((item) => item.lap), 1)
  const x = (value) => left + (value / lastLap) * (width - left - right)
  const y = (value) => top + (1 - value) * (height - top - bottom)
  const key = metric === 'win' ? 'winProbability' : 'podiumProbability'
  const points = history.map((item) => x(item.lap) + ',' + y(item[key])).join(' ')
  return (
    <svg viewBox={'0 0 ' + width + ' ' + height} className="chart" role="img" aria-label={metric + ' probability through lap ' + lastLap}>
      {[0, .25, .5, .75, 1].map((tick) => <g key={tick}><line x1={left} x2={width - right} y1={y(tick)} y2={y(tick)} className="grid" /><text x={left - 6} y={y(tick) + 4} textAnchor="end" className="axis">{tick * 100}%</text></g>)}
      <polyline points={points} fill="none" stroke="var(--accent)" strokeWidth="3" strokeLinejoin="round" />
      <text x={width / 2} y={height - 6} textAnchor="middle" className="axis">Only laps 0–{lastLap} returned by the API</text>
    </svg>
  )
}

export default function Replay() {
  const { race, raceId, inRaceModelId, driverId, setDriverId, lap, setLap } = useApp()
  const [manifest, setManifest] = useState(null)
  const [snapshot, setSnapshot] = useState(null)
  const [history, setHistory] = useState([])
  const [metric, setMetric] = useState('win')
  const [speed, setSpeed] = useState(1)
  const [playing, setPlaying] = useState(false)
  const [loading, setLoading] = useState(false)
  const [error, setError] = useState('')
  const requestId = useRef(0)

  useEffect(() => {
    setPlaying(false); setManifest(null); setSnapshot(null); setHistory([]); setError('')
    if (!raceId) return
    const controller = new AbortController()
    api.lapManifest(raceId, inRaceModelId, { signal: controller.signal })
      .then((value) => { setManifest(value); setLap(value.firstAvailableLap) })
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [raceId, inRaceModelId, setLap])

  useEffect(() => {
    if (!manifest || !manifest.availableLaps.includes(lap)) return
    const controller = new AbortController()
    const currentRequest = ++requestId.current
    setLoading(true); setError('')
    api.lap(raceId, lap, inRaceModelId, { signal: controller.signal })
      .then((value) => {
        if (currentRequest !== requestId.current) return
        setSnapshot(value)
        setDriverId((currentDriver) => value.drivers.some((driver) => driver.driverId === currentDriver) ? currentDriver : value.drivers[0]?.driverId || '')
      })
      .catch((requestError) => {
        if (requestError.name !== 'AbortError' && currentRequest === requestId.current) {
          setPlaying(false); setError(requestError.message)
        }
      })
      .finally(() => currentRequest === requestId.current && setLoading(false))
    return () => controller.abort()
  }, [manifest, raceId, lap, inRaceModelId, setDriverId])

  useEffect(() => {
    setHistory([])
    if (!driverId || !snapshot) return
    const controller = new AbortController()
    api.history(raceId, driverId, lap, inRaceModelId, { signal: controller.signal })
      .then((value) => setHistory(value.history))
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [raceId, driverId, lap, inRaceModelId, snapshot])

  useEffect(() => {
    if (!playing || loading || !manifest) return
    const index = manifest.availableLaps.indexOf(lap)
    if (index < 0 || index >= manifest.availableLaps.length - 1) { setPlaying(false); return }
    const timer = setTimeout(() => setLap(manifest.availableLaps[index + 1]), 1000 / speed)
    return () => clearTimeout(timer)
  }, [playing, loading, manifest, lap, speed, setLap])

  const currentIndex = manifest?.availableLaps.indexOf(lap) ?? -1
  const selected = useMemo(() => snapshot?.drivers.find((driver) => driver.driverId === driverId), [snapshot, driverId])
  const previous = history.length > 1 ? history[history.length - 2] : null
  const current = history.at(-1)
  const delta = previous && current ? current.winProbability - previous.winProbability : null

  return (
    <div className="stack">
      <div className="page-head"><div><div className="eyebrow">Spoiler-safe historical playback</div><h1>Race Replay</h1></div><span className="pill">No live session connected</span></div>
      {!race?.capabilities.replay && <Notice kind="warning"><b>Replay unavailable for this race.</b> The downloaded in-race branch contains pipeline code but not the exported <code>predictions.parquet</code>. No mock probabilities are substituted.</Notice>}
      {error && <Notice kind="error">{error}</Notice>}
      {!manifest && !error && race?.capabilities.replay && <Loading label="Loading lap manifest…" />}
      {manifest && <>
        <Card className="transport"><div className="transport-row">
          <button className="btn" onClick={() => { setPlaying(false); setLap(manifest.firstAvailableLap) }}>Reset</button>
          <button className="btn" disabled={currentIndex <= 0 || loading} onClick={() => setLap(manifest.availableLaps[currentIndex - 1])}>Previous</button>
          <button className="btn primary play" disabled={loading} onClick={() => setPlaying((value) => !value)}>{playing ? 'Pause' : 'Play'}</button>
          <button className="btn" disabled={currentIndex >= manifest.availableLaps.length - 1 || loading} onClick={() => setLap(manifest.availableLaps[currentIndex + 1])}>Next</button>
          <b>Lap {lap}</b>
          <input className="slider" type="range" min="0" max={manifest.availableLaps.length - 1} value={Math.max(0, currentIndex)} onChange={(event) => { setPlaying(false); setLap(manifest.availableLaps[Number(event.target.value)]) }} aria-label="Replay lap" />
          <select value={speed} onChange={(event) => setSpeed(Number(event.target.value))} aria-label="Playback speed"><option value="1">1×</option><option value="2">2×</option><option value="4">4×</option></select>
        </div></Card>
        {loading && <Loading label={'Loading lap ' + lap + '…'} />}
        {snapshot && !loading && <div className="grid-2-1">
          <Card title="Timing tower" right={<span className="small muted">Snapshot allowlist</span>}>
            <div className="table-scroll"><table className="table tight"><thead><tr><th>P</th><th>Driver</th><th>Gap</th><th>Tyre</th><th>Stops</th><th>Win</th><th>Podium</th></tr></thead><tbody>
              {snapshot.drivers.map((driver) => <tr key={driver.driverId} className={driver.driverId === driverId ? 'sel' : ''} onClick={() => setDriverId(driver.driverId)}><td>{driver.position}</td><td><DriverTag code={driver.code} team={driver.team} /></td><td>{driver.position === 1 ? 'Leader' : driver.gapToLeader == null ? '—' : `+${Number(driver.gapToLeader).toFixed(3)}s`}</td><td>{driver.compound || 'UNKNOWN'} {driver.tyreLife == null ? '' : '· ' + driver.tyreLife}</td><td>{driver.stops ?? '—'}</td><td>{pct(driver.winProbability)}</td><td>{pct(driver.podiumProbability)}</td></tr>)}
            </tbody></table></div>
          </Card>
          <div className="stack">
            <Card title={(selected?.code || 'Driver') + ' probability'} right={<div className="seg small"><button className={metric === 'win' ? 'on' : ''} onClick={() => setMetric('win')}>Win</button><button className={metric === 'podium' ? 'on' : ''} onClick={() => setMetric('podium')}>Podium</button></div>}><HistoryChart history={history} metric={metric} /></Card>
            <Card title="Latest change">{delta == null ? <span className="muted small">No adjacent earlier snapshot.</span> : <><b className={delta >= 0 ? 'pos-t' : 'neg-t'}>{delta >= 0 ? '+' : ''}{(delta * 100).toFixed(1)} percentage points</b><p className="small muted">Descriptive probability delta from the previous available snapshot; not a causal explanation.</p></>}</Card>
          </div>
        </div>}
        <Notice>Only the current snapshot and selected driver's history through lap {lap} are requested. Final results and future lap rows are not part of these responses.</Notice>
      </>}
    </div>
  )
}
