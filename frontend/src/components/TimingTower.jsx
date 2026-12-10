import { memo } from 'react'
import { Card, DriverTag, pct } from './ui.jsx'

/**
 * The lap snapshot table.
 *
 * Memoised, and deliberately given no dependency on the playback clock. The numbers in it only
 * change when a lap completes, but it is twenty rows of seven cells, so re-rendering it with the
 * clock was costing about 90 ms several times a second and starving the animation.
 */
const lapTime = (s) => (s == null ? '—' : `${Math.floor(s / 60)}:${(s % 60).toFixed(1).padStart(4, '0')}`)
// Gap to the car ahead now: + still behind it, − in front of it
const sec = (v) => (v == null ? '—' : `${v < 0 ? '−' : '+'}${Math.abs(v).toFixed(1)}s`)

function TimingTower({ drivers, lap, selectedId, onSelect, showOutlook = false }) {
  return (
    <Card title="Timing tower" right={<span className="small muted">Lap {lap} snapshot</span>}>
      <div className="table-scroll">
        <table className="table tight replay-table">
          <thead>
            <tr><th>P</th><th title="Where the car started">Grid</th><th>Driver</th><th>Gap</th><th>Tyre</th><th>Stops</th><th>Win</th><th>Podium</th>
              {showOutlook && <>
                <th title="Forecast lap time for the next lap (replay backtest, not live)">Next lap</th>
                <th title="Forecast gap to the car ahead now, after the next lap; 80% range">To car ahead</th>
                <th title="Chance of entering the pits next lap (weak signal)">Pit</th>
              </>}
            </tr>
          </thead>
          <tbody>
            {drivers.map((driver) => (
              <tr
                key={driver.driverId}
                className={driver.driverId === selectedId ? 'sel' : ''}
                onClick={() => onSelect(driver.driverId)}
              >
                <td>{driver.position}</td>
                <td className="grid-cell">
                  {driver.grid == null ? '—' : Math.round(driver.grid)}
                  {driver.grid != null && driver.position != null && (
                    <span className={`grid-delta ${driver.grid - driver.position > 0 ? 'up' : driver.grid - driver.position < 0 ? 'down' : 'flat'}`}>
                      {driver.grid - driver.position > 0 ? `+${Math.round(driver.grid - driver.position)}`
                        : driver.grid - driver.position < 0 ? Math.round(driver.grid - driver.position) : '·'}
                    </span>
                  )}
                </td>
                <td><DriverTag code={driver.code} team={driver.team} /></td>
                <td>
                  {driver.position === 1
                    ? 'Leader'
                    : driver.gapToLeader == null ? '—' : `+${Number(driver.gapToLeader).toFixed(3)}s`}
                </td>
                <td>{driver.compound || 'UNKNOWN'} {driver.tyreLife == null ? '' : `· ${driver.tyreLife}`}</td>
                <td>{driver.stops ?? '—'}</td>
                <td className="prob-value">{pct(driver.winProbability)}</td>
                <td className="prob-value">{pct(driver.podiumProbability)}</td>
                {showOutlook && (driver.outlook && !driver.outlook.neutral ? <>
                  <td className="prob-value">{lapTime(driver.outlook.lapTime?.value)}</td>
                  <td className="prob-value">
                    {driver.outlook.aheadCode ? `${sec(driver.outlook.gapToCarAhead?.value)}` : '—'}
                    {driver.outlook.gapToCarAhead?.low != null && driver.outlook.aheadCode
                      ? <span className="small muted"> {sec(driver.outlook.gapToCarAhead.low)} to {sec(driver.outlook.gapToCarAhead.high)}</span> : null}
                  </td>
                  <td className="prob-value">{driver.outlook.pitNextLap == null ? '—' : pct(driver.outlook.pitNextLap)}</td>
                </> : <><td>—</td><td>—</td><td>—</td></>)}
              </tr>
            ))}
          </tbody>
        </table>
      </div>
    </Card>
  )
}

export default memo(TimingTower)
