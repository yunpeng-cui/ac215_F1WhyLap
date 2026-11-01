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
      </div>
    </div>
  )
}

export default memo(DriverCard)
