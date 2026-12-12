import { useEffect, useMemo, useState } from 'react'
import { useApp } from '../App.jsx'
import { api } from '../data/api.js'
import { useAdvanced } from '../data/mlFamiliarity.js'
import { PreRaceModelOptions, preRaceModelLabel } from '../components/PreRaceModels.jsx'
import { AdvancedToggle, Bar, Card, DriverTag, Loading, Notice, Stat, pct, position, teamColor } from '../components/ui.jsx'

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

// Why the three favourites are favourites: exact SHAP values against an average entry
function WhyFavourites({ drivers }) {
  const top = drivers.filter((driver) => driver.shap).slice()
    .sort((a, b) => (b.winProbability ?? 0) - (a.winProbability ?? 0)).slice(0, 3)
  if (!top.length) return null
  return (
    <Card title="Why these favourites"
      info={`Points added to or taken from an average driver's ${(100 * (top[0].shap.referenceProbability ?? 0)).toFixed(1)}% win chance.`}>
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
    </Card>
  )
}

// [field, label, how to print it, lower is better?] for the per-race scorecard
const SCORE_COLUMNS = [
  ['win_brier', 'Win Brier', (v) => v.toFixed(4), true],
  ['podium_brier', 'Podium Brier', (v) => v.toFixed(4), true],
  ['winner_log_loss', 'Winner log loss', (v) => v.toFixed(2), true],
  ['winner_probability', 'Winner’s chance', (v) => pct(v), false],
  ['podium_hits', 'Podium picks right', (v) => `${Number(v).toFixed(Number.isInteger(v) ? 0 : 1)}/3`, false],
  ['position_mae', 'Finish error (MAE)', (v) => v.toFixed(2), true],
]
const BASELINE_NAMES = { grid: 'Grid order (baseline)', historical_grid: 'Grid-slot history (baseline)' }
const fmt = (column, value) => (value == null ? '—' : column[2](value))

// How the forecast scored once the race was run: Brier scores, log loss, hits and finish error,
// against the two grid baselines and this model's own season average
function ForecastScore({ scores, modelId, models, advanced }) {
  const mine = scores.models?.[modelId]
  if (!mine) return null
  const season = scores.seasonAverage?.[modelId]
  const baseline = scores.baselines?.historical_grid
  const beat = baseline && mine.win_brier < baseline.win_brier
  const name = (id) => preRaceModelLabel(models.find((m) => m.id === id) || { id, name: id }, advanced)
  const rows = [
    ...Object.keys(scores.models)
      .filter((id) => advanced || id === modelId)
      .map((id) => ({ id, label: name(id), row: scores.models[id], model: true })),
    ...Object.entries(scores.baselines || {})
      .filter(([id]) => advanced || id === 'historical_grid')
      .map(([id, row]) => ({ id, label: BASELINE_NAMES[id] || id, row, model: false })),
  ]
  const best = Object.fromEntries(SCORE_COLUMNS.map(([key, , , lower]) => {
    const values = rows.map((r) => r.row[key]).filter((v) => v != null)
    return [key, lower ? Math.min(...values) : Math.max(...values)]
  }))
  return (
    <Card title="How this forecast scored"
      info="Brier score: the average squared gap between each driver's predicted chance and what happened (1 if it happened, 0 if not). 0 is perfect; lower is better. Log loss: how surprised the model was by the actual winner (lower is better). Win Brier averages over every driver, so a race with one clear favourite scores lower than an open one even when both forecasts were good: compare a race with its season average and with the baselines."
      >
      <p className="small muted">{scores.split === 'test' ? 'Held-out test race' : 'Validation race'} · model fitted on the {scores.trainRaces} races before it</p>
      <div className="stats">
        <Stat label="Win Brier" value={mine.win_brier?.toFixed(4)}
          note={baseline ? <span className={beat ? 'pos-t' : 'neg-t'}>{beat ? 'better' : 'worse'} than grid history ({baseline.win_brier.toFixed(4)})</span> : null} />
        <Stat label="Podium Brier" value={mine.podium_brier?.toFixed(4)} note={season ? `season average ${season.podium_brier.toFixed(4)}` : null} />
        <Stat label="Winner's chance" value={pct(mine.winner_probability)} note={mine.winner_rank === 1 ? 'the favourite won' : `winner was ranked #${mine.winner_rank}`} />
        <Stat label="Podium picks right" value={`${mine.podium_hits}/3`} note={`finish error ${mine.position_mae?.toFixed(2)} places`} />
      </div>
      <div className="table-scroll"><table className="table"><thead><tr><th>Forecast</th>{SCORE_COLUMNS.map(([key, label]) => <th key={key}>{label}</th>)}</tr></thead>
        <tbody>
          {rows.map(({ id, label, row, model }) => <tr key={id}>
            <td>{id === modelId ? <b>{label}</b> : <span className={model ? '' : 'muted'}>{label}</span>}</td>
            {SCORE_COLUMNS.map((column) => <td key={column[0]} className={rows.length > 1 && row[column[0]] === best[column[0]] ? 'pos-t' : ''}>{fmt(column, row[column[0]])}</td>)}
          </tr>)}
          {season && <tr className="muted"><td>{name(modelId)} · {scores.raceId.slice(0, 4)} season average ({season.races} races)</td>
            {SCORE_COLUMNS.map((column) => <td key={column[0]}>{column[0] === 'winner_probability' ? '—' : fmt(column, season[column[0]])}</td>)}</tr>}
        </tbody>
      </table></div>
      <p className="small muted">Every forecast here was made by a model refitted on all races before this one, so none of these numbers saw the result. The best value in each column is green.</p>
    </Card>
  )
}

// Pre-Race page: forecast table for the selected race, optional model comparison and actual results
export default function PreRace() {
  const { races, race, raceId, changeRace, preRaceModelId, setPreRaceModelId, preRaceModels = [] } = useApp()
  const [advanced] = useAdvanced()
  const [forecast, setForecast] = useState(null)
  const [comparison, setComparison] = useState(null)
  const [showComparison, setShowComparison] = useState(false)
  const [showActual, setShowActual] = useState(false)
  const [results, setResults] = useState(null)
  const [scores, setScores] = useState(null)
  const [sort, setSort] = useState('win')
  const [error, setError] = useState('')

  // Load the forecast whenever race or model changes (the previous request is aborted)
  useEffect(() => {
    setForecast(null); setComparison(null); setResults(null); setShowActual(false); setError('')
    if (!raceId || !race?.capabilities.preRace || !preRaceModelId) return
    const controller = new AbortController()
    api.prerace(raceId, preRaceModelId, { signal: controller.signal })
      .then(setForecast)
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    return () => controller.abort()
  }, [raceId, race?.capabilities.preRace, preRaceModelId])

  // Optional: also load the other model, shown as an extra column (advanced view only)
  const comparing = advanced && showComparison
  useEffect(() => {
    setComparison(null)
    if (!comparing || !raceId) return
    const fallback = preRaceModels.find((model) => model.default)?.id || 'expanded'
    const other = preRaceModelId === 'original' ? fallback : 'original'
    const controller = new AbortController()
    api.prerace(raceId, other, { signal: controller.signal }).then(setComparison).catch(() => {})
    return () => controller.abort()
  }, [comparing, raceId, preRaceModelId, preRaceModels])

  // Optional: load the real finish order, only when 'show actual' is on (so the outcome is not spoiled)
  useEffect(() => {
    setResults(null); setScores(null)
    if (!showActual || !raceId) return
    const controller = new AbortController()
    api.results(raceId, { signal: controller.signal })
      .then(setResults)
      .catch((requestError) => requestError.name !== 'AbortError' && setError(requestError.message))
    // Older artifacts have no per-race scores; the page then shows the table without the scorecard
    api.preraceScores(raceId, { signal: controller.signal }).then(setScores).catch(() => {})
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
  // Some races only have replay data. Said under the race picker rather than instead of the page,
  // so there is still a way to choose another race from here.
  const unavailable = Boolean(race && !race.capabilities.preRace)

  return (
    <div className="stack">
      <div className="page-head"><h1>Pre-Race forecast</h1><AdvancedToggle /></div>
      <Card>
        <div className="control-row">
          <label>Race <select value={raceId} onChange={(event) => changeRace(event.target.value)} disabled={!races.length}>{!races.length && <option>Loading races…</option>}{races.map((item) => <option key={item.raceId} value={item.raceId} disabled={!item.capabilities.preRace}>{item.season} R{item.round} · {item.name}{item.capabilities.preRace ? '' : ' · unavailable'}</option>)}</select></label>
          <label>Model <select value={preRaceModelId} onChange={(event) => setPreRaceModelId(event.target.value)}><PreRaceModelOptions models={preRaceModels} advanced={advanced} selected={preRaceModelId} /></select></label>
          {advanced && <label className="check"><input type="checkbox" checked={showComparison} onChange={(event) => setShowComparison(event.target.checked)} /> Compare models</label>}
          <label className="check"><input type="checkbox" checked={showActual} onChange={(event) => setShowActual(event.target.checked)} /> Show actual results</label>
        </div>
      </Card>
      {unavailable && <Notice kind="warning">No forecast for this race. Pick another one above.</Notice>}
      {error && <Notice kind="error">{error}</Notice>}
      {!forecast && !error && !unavailable && <Loading label="Loading forecast…" />}
      {/* Driver table (+ predicted vs actual plot when actual results are shown) */}
      {forecast && <>
        <div className={showActual ? 'grid-2-1' : 'stack'}>
          <Card title="Driver predictions" right={<div className="seg small" aria-label="Sort driver predictions"><button className={sort === 'win' ? 'on' : ''} onClick={() => setSort('win')}>Win chance</button><button className={sort === 'finish' ? 'on' : ''} onClick={() => setSort('finish')}>Finish</button><button className={sort === 'grid' ? 'on' : ''} onClick={() => setSort('grid')}>Grid</button></div>}>
            <div className="table-scroll"><table className="table"><thead><tr><th>Driver</th><th className="hide-sm">Team</th><th>Grid</th><th>Predicted finish</th>{comparing && <th>{comparison ? preRaceModelLabel(comparison.model, advanced) : 'Comparison'}</th>}<th>Win</th><th>Podium</th>{showActual && <><th>Actual</th><th title="Positions between predicted and actual finish">Off by</th></>}</tr></thead>
              <tbody>{rows.map((row) => <tr key={row.driverId}><td><DriverTag code={row.code} team={row.team} /></td><td className="small hide-sm">{row.team}</td><td>P{row.grid}</td><td><b>{position(row.predictedFinish)}</b></td>{comparing && <td>{row.comparison ? position(row.comparison.predictedFinish) : '…'}</td>}<td><div className="bar-cell"><Bar value={row.winProbability} max={0.6} color={teamColor(row.team)} /><span>{pct(row.winProbability)}</span></div></td><td>{pct(row.podiumProbability)}</td>{showActual && <><td>{row.actual == null ? '—' : `P${row.actual}`}</td><td>{row.actual == null ? '—' : Math.abs(row.predictedFinish - row.actual).toFixed(1)}</td></>}</tr>)}</tbody>
            </table></div>
          </Card>
          {showActual && (results
            ? <Card title="Predicted vs actual" info="On the diagonal the prediction was exact. Above it the driver finished better than predicted; below it, worse."><ErrorPlot rows={actualRows} /></Card>
            : <Card title="Predicted vs actual"><Loading label="Loading results…" /></Card>)}
        </div>
        {showActual && scores && <ForecastScore scores={scores} modelId={preRaceModelId} models={preRaceModels} advanced={advanced} />}
        <WhyFavourites drivers={forecast.drivers} />
      </>}
    </div>
  )
}
