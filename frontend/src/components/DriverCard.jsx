import { memo, useState } from 'react'
import { pct } from './ui.jsx'

/**
 * Who a car belongs to, shown in the corner of the track rather than as a tooltip.
 *
 * A tooltip pinned to a moving car is hard to read and hard to hit. The circuit never fills its
 * bounding box, so the card goes in the space the track leaves empty and stays still.
 *
 * The portrait is F1's own and is loaded straight from their media host; if it does not load the
 * card falls back to the team colour and the three-letter code, which is all the identity the
 * rest of the page uses anyway.
 */
function DriverCard({ driver, row, position, lap, lapsDown }) {
  const [broken, setBroken] = useState(false)
  if (!driver) return null
  const colour = driver.colour || '#888'

  return (
    <div className="driver-card" style={{ '--team': colour }}>
      <div className="dc-portrait">
        {driver.headshot && !broken
          ? <img src={driver.headshot} alt="" onError={() => setBroken(true)} />
          : <span className="dc-fallback">{driver.code}</span>}
      </div>
      <div className="dc-body">
        <div className="dc-name">{driver.name || driver.code}</div>
        <div className="dc-team"><span className="dc-chip" />{driver.team}</div>
        <div className="dc-stats">
          {position ? <span><b>P{position}</b> on track</span> : null}
          {lapsDown > 0 ? <span className="dc-down">{lapsDown} lap{lapsDown > 1 ? 's' : ''} down</span> : null}
          {lap ? <span>lap {lap}</span> : null}
        </div>
        {row && (
          <div className="dc-probs">
            <span>Win <b>{row.winProbability == null ? '—' : pct(row.winProbability)}</b></span>
            <span>Podium <b>{row.podiumProbability == null ? '—' : pct(row.podiumProbability)}</b></span>
            {row.compound ? <span className="dc-tyre">{row.compound}{row.tyreLife == null ? '' : ` · ${row.tyreLife}`}</span> : null}
          </div>
        )}
        {row?.outlook && <Outlook forecast={row.outlook} />}
        {row?.checked && <Checked forecast={row.checked} />}
      </div>
    </div>
  )
}

// Lap time as m:ss.s; gaps in seconds. A missing value stays a dash, never zero.
const lapTime = (s) => (s == null ? '—' : `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`)
// Gap to a fixed car: + still behind it, − in front of it (a forecast pass)
const signed = (v) => (v == null ? '—' : `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(1)}s`)
const range =(f, fmt) => (f?.low != null && f?.high != null ? `${fmt(f.low)}–${fmt(f.high)}` : null)
const SOURCE = (f) => `Forecast for lap ${f.forLap} from lap ${f.fromLap} timing, by a model trained on seasons up to ${f.trainedThrough}. Replay backtest, not live.`

/**
 * Next lap, for the selected car only: expected lap time, gap to the car ahead now, pit chance.
 * Under a safety car, VSC or red flag the model has almost no skill, so it says so instead.
 */
function Outlook({ forecast: f }) {
  if (f.neutral) {
    return <div className="dc-outlook muted" title={SOURCE(f)}>Next lap · neutralised, no forecast shown</div>
  }
  const lt = f.lapTime
  const ga = f.gapToCarAhead
  return (
    <div className="dc-outlook" title={SOURCE(f)}>
      <span className="dc-ol-label">Next lap</span>
      {lt?.value != null && (
        <span>Lap <b>{lapTime(lt.value)}</b>{range(lt, lapTime) && <small> {range(lt, lapTime)}</small>}</span>
      )}
      {ga?.value != null && f.aheadCode && (
        <span title={`Gap to ${f.aheadCode}, the car ahead now: + means still behind, − means in front of ${f.aheadCode}`}>
          To {f.aheadCode} <b>{signed(ga.now)} → {signed(ga.value)}</b>
          {ga.low != null && ga.high != null && <small> {signed(ga.low)} to {signed(ga.high)}</small>}
        </span>
      )}
      {f.pitNextLap != null && (
        <span title="Pit-entry chance is a weak signal: right about one time in five when it flags a stop">
          Pit <b>{pct(f.pitNextLap)}</b>
        </span>
      )}
    </div>
  )
}

/** Last lap's forecast beside what happened: the honest way to show whether to trust the line above. */
function Checked({ forecast: f }) {
  const lt = f.lapTime
  if (f.neutral || lt?.value == null || lt?.actual == null) return null
  const inside = lt.low != null && lt.high != null ? lt.actual >= lt.low && lt.actual <= lt.high : null
  return (
    <div className="dc-check" title={`Forecast made at lap ${f.fromLap} for lap ${f.forLap}`}>
      Lap {f.forLap}: forecast {lapTime(lt.value)} · actual <b>{lapTime(lt.actual)}</b>
      {inside == null ? '' : inside ? <span className="ok"> ✓ in range</span> : <span className="miss"> outside range</span>}
    </div>
  )
}

export default memo(DriverCard)
