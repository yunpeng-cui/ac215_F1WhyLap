import { useEffect, useMemo, useState } from 'react'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { modelName } from '../components/ModelSwitch.jsx'
import { useMlFamiliarity } from '../data/mlFamiliarity.js'
import { Bar, Card, DriverTag, Loading, Notice, pct, position, teamColor } from '../components/ui.jsx'

// Predicted vs actual finish for one race (hand-drawn SVG). Points on the y=x line = perfect prediction
function ErrorPlot({ rows }) {
  if (!rows.length) return null
  const size = 300, pad = 34, max = Math.max(20, ...rows.flatMap((row) => [row.predictedFinish, row.actual].filter(Boolean)))
  const x = (value) => pad + ((Number(value) - 1) / Math.max(1, max - 1)) * (size - pad * 2)
  const y = (value) => size - pad - ((Number(value) - 1) / Math.max(1, max - 1)) * (size - pad * 2)
  const ticks = [1, 5, 10, 15, 20].filter((tick) => tick <= max)
  return (
    <svg viewBox={`0 0 ${size} ${size}`} className="chart square" role="img" aria-label="Predicted versus actual finishing position">
      {ticks.map((tick) => <g key={tick}><line x1={x(tick)} x2={x(tick)} y1={y(1)} y2={y(max)} className="grid" /><line x1={x(1)} x2={x(max)} y1={y(tick)} y2={y(tick)} className="grid" /><text x={x(tick)} y={size - 20} textAnchor="middle" className="axis">{tick}</text><text x={pad - 8} y={y(tick) + 3} textAnchor="end" className="axis">{tick}</text></g>)}
      <line x1={x(1)} y1={y(1)} x2={x(max)} y2={y(max)} className="diag" />
      {rows.map((row) => <circle key={row.driverId} cx={x(row.predictedFinish)} cy={y(row.actual)} r="4" fill={teamColor(row.team)}><title>{row.code}: predicted {position(row.predictedFinish)}, actual P{row.actual}</title></circle>)}
      <text x={size / 2} y={size - 5} textAnchor="middle" className="axis">Predicted finish</text>
      <text x="10" y={size / 2} textAnchor="middle" className="axis" transform={`rotate(-90 10 ${size / 2})`}>Actual finish</text>
    </svg>
  )
}

// Why the model rates the three favourites as it does: exact SHAP values against an average entry
function WhyFavourites({ drivers }) {
  const top = drivers.filter((driver) => driver.shap).slice()
    .sort((a, b) => (b.winProbability ?? 0) - (a.winProbability ?? 0)).slice(0, 3)
  if (!top.length) return null
  return (
    <Card title="Why these favourites" right={<span className="small muted">what moved each win probability</span>}>
      <div className="explain-grid">
        {top.map((driver) => (
          <section className="explain-card" key={driver.driverId}>
            <h4><DriverTag code={driver.code} team={driver.team} /></h4>
            <p className="small">{driver.shap.plain}</p>
            <div className="factor-bars">
              {driver.shap.factors.slice(0, 4).map((factor) => (
                <div className="factor-row two" key={factor.feature}>
                  <span className="factor-label">{factor.label}</span>
                  <span className={`factor-value ${factor.points >= 0 ? 'up' : 'down'}`}>
                    {factor.points >= 0 ? '+' : '−'}{Math.abs(factor.points * 100).toFixed(1)} pts
                  </span>
                </div>
              ))}
            </div>
          </section>
        ))}
      </div>
      <p className="small muted">Each number is how much one input moved the model's win probability compared with
        an average entry; together they add up to the probability in the table. They describe the model, not
        what will happen.</p>
    </Card>
  )
}

// Pre-Race page: forecast table for the selected race, optional model comparison and actual results
export default function PreRace() {
  const { races, race, raceId, changeRace, preRaceModelId, setPreRaceModelId } = useApp()
  const familiar = useMlFamiliarity()[0] === 'familiar'
  const [forecast, setForecast] = useState(null)
  const [comparison, setComparison] = useState(null)
  const [showComparison, setShowComparison] = useState(false)
  const [showActual, setShowActual] = useState(false)
  const [results, setResults] = useState(null)
  const [sort, setSort] = useState('win')
  const [error, setError] = useState('')

  // Load the forecast whenever race or model changes (the previous request is aborted)
  useEffect(() => {
    setForecast(null); setComparison(null); setResults(null); setShowActual(false); setError('')
    if (!raceId || !race?.capabilities.preRace) return
    const controller = new AbortController()
    api.prerace(raceId, preRaceModelId, { signal: controller.signal })
      .then(setForecast)
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [raceId, race?.capabilities.preRace, preRaceModelId])

  // Optional: also load the other model, shown as an extra column
  useEffect(() => {
    setComparison(null)
    if (!showComparison || !raceId) return
    const other = preRaceModelId === 'original' ? 'expanded' : 'original'
    const controller = new AbortController()
    api.prerace(raceId, other, { signal: controller.signal }).then(setComparison).catch(() => {})
    return () => controller.abort()
  }, [showComparison, raceId, preRaceModelId])

  // Optional: load the real finish order, only when 'show actual' is on (so the outcome is not spoiled)
  useEffect(() => {
    setResults(null)
    if (!showActual || !raceId) return
    const controller = new AbortController()
    api.results(raceId, { signal: controller.signal })
      .then(setResults)
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [showActual, raceId])

  // Join forecast + comparison + actual by driverId, then sort by the chosen column
  const rows = useMemo(() => {
    if (!forecast) return []
    const resultMap = new Map((results?.results || []).map((result) => [result.driverId, result.finishPosition]))
    const compareMap = new Map((comparison?.drivers || []).map((driver) => [driver.driverId, driver]))
    const joined = forecast.drivers.map((driver) => ({ ...driver, actual: resultMap.get(driver.driverId), comparison: compareMap.get(driver.driverId) }))
    return joined.sort((a, b) => {
      if (sort === 'grid') return a.grid - b.grid || a.driverId.localeCompare(b.driverId)
      if (sort === 'finish') return a.predictedFinish - b.predictedFinish || a.driverId.localeCompare(b.driverId)
      return b.winProbability - a.winProbability || a.driverId.localeCompare(b.driverId)
    })
  }, [forecast, results, comparison, sort])

  // Rows that can be drawn on the predicted vs actual plot
  const actualRows = rows.filter((row) => Number.isFinite(row.predictedFinish) && Number.isFinite(row.actual))
  // Some races only have replay data
  if (race && !race.capabilities.preRace) return <Notice kind="warning">Pre-race predictions are unavailable for this race. Choose a race with the Pre-Race badge.</Notice>

  return (
    <div className="stack">
      <div className="page-head"><h1>Pre-Race forecast</h1></div>
      {/* Step 1: pick a race. Step 2: model, comparison and 'show actual' toggles */}
      <div className="workflow-controls">
        <section className="workflow-step"><span className="workflow-number">1</span><div><b>Select race</b><select value={raceId} onChange={(event) => changeRace(event.target.value)} disabled={!races.length}>{!races.length && <option>Loading races…</option>}{races.map((item) => <option key={item.raceId} value={item.raceId} disabled={!item.capabilities.preRace}>{item.season} R{item.round} · {item.name}{item.capabilities.preRace ? '' : ' · unavailable'}</option>)}</select>{forecast && <span className="selected-race-meta">Race {forecast.season} R{forecast.round} · {forecast.driverCount} drivers</span>}</div></section>
        <section className="workflow-step"><span className="workflow-number">2</span><div><b>Choose options</b><div className="control-row"><label>Model <select value={preRaceModelId} onChange={(event) => setPreRaceModelId(event.target.value)}>{familiar ? <><option value="original">Original · default</option><option value="expanded">Expanded · experiment</option></> : <><option value="original">Simple · default</option><option value="expanded">Complex</option></>}</select></label><label className="check"><input type="checkbox" checked={showComparison} onChange={(event) => setShowComparison(event.target.checked)} /> Compare models</label><label className="check"><input type="checkbox" checked={showActual} onChange={(event) => setShowActual(event.target.checked)} /> Show actual results</label></div></div></section>
      </div>
      {error && <Notice kind="error">{error}</Notice>}
      {!forecast && !error && <Loading label="Loading exported pre-race predictions…" />}
      {/* Driver table (+ predicted vs actual plot when actual results are shown) */}
      {forecast && <>
        <div className={showActual ? 'grid-2-1' : 'stack'}>
          <Card title="Driver predictions" right={<div className="seg small" aria-label="Sort driver predictions"><button className={sort === 'win' ? 'on' : ''} onClick={() => setSort('win')}>Predicted win probability</button><button className={sort === 'finish' ? 'on' : ''} onClick={() => setSort('finish')}>Predicted finish</button><button className={sort === 'grid' ? 'on' : ''} onClick={() => setSort('grid')}>Starting grid</button></div>}>
            <div className="table-scroll"><table className="table"><thead><tr><th>Driver</th><th>Team</th><th>Starting grid</th><th>Predicted finish</th>{showComparison && <th>{comparison ? modelName(comparison.model.id, comparison.model.name) : 'Comparison'}</th>}<th>Win probability</th><th>Podium probability</th>{showActual && <><th>Actual</th><th>|Error|</th></>}</tr></thead>
              <tbody>{rows.map((row) => <tr key={row.driverId}><td><DriverTag code={row.code} team={row.team} /></td><td className="small">{row.team}</td><td>P{row.grid}</td><td><b>{position(row.predictedFinish)}</b></td>{showComparison && <td>{row.comparison ? position(row.comparison.predictedFinish) : '…'}</td>}<td><div className="bar-cell"><Bar value={row.winProbability} max={0.6} color={teamColor(row.team)} /><span>{pct(row.winProbability)}</span></div></td><td>{pct(row.podiumProbability)}</td>{showActual && <><td>{row.actual == null ? '—' : `P${row.actual}`}</td><td>{row.actual == null ? '—' : Math.abs(row.predictedFinish - row.actual).toFixed(1)}</td></>}</tr>)}</tbody>
            </table></div>
          </Card>
          {showActual && (results
            ? <Card title="Predicted vs actual" right={<span className="pill">This race</span>}><ErrorPlot rows={actualRows} /><p className="small muted">The bottom-left to top-right y=x line is a perfect prediction. Points above it finished in a numerically better position than predicted; points below it finished worse.</p></Card>
            : <Card title="Predicted vs actual"><Loading label="Loading historical results…" /></Card>)}
        </div>
        <WhyFavourites drivers={forecast.drivers} />
      </>}
    </div>
  )
}
