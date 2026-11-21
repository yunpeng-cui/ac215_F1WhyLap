import { useEffect, useState } from 'react'
import { api } from '../data/api.js'
import { Card, Notice } from './ui.jsx'
import { useAdvanced } from '../data/mlFamiliarity.js'

/**
 * How the field qualified for a race, read from the pack the runner published.
 *
 * Deliberately titled "Qualifying result" and not "Starting grid". They are different lists: grid
 * penalties, pit-lane starts and stewards' decisions are applied after qualifying ends and are
 * nowhere in this data. Calling it a grid would be a claim this page cannot support, and the one
 * weekend it is wrong is the weekend somebody reads it off the screen on air.
 */

// A segment-aware gap. A Q1 gap is measured against the Q1 leader, so printing it in the same
// column as a Q3 gap without saying which is a comparison the timing never made.
function gap(row) {
  if (row.gapToLeader == null) return '—'
  const value = row.gapToLeader === 0 ? '—' : `+${row.gapToLeader.toFixed(3)}`
  return row.gapSegment ? `${value} (Q${row.gapSegment})` : value
}

function lapTime(seconds) {
  if (seconds == null) return '—'
  const m = Math.floor(seconds / 60)
  const s = (seconds % 60).toFixed(3)
  return m ? `${m}:${s.padStart(6, '0')}` : s
}

export default function QualifyingResult({ sessionKey }) {
  const [result, setResult] = useState(null)
  const [error, setError] = useState('')
  const [advanced] = useAdvanced()

  useEffect(() => {
    const controller = new AbortController()
    setResult(null)
    setError('')
    api.qualifying(sessionKey, { signal: controller.signal })
      .then(setResult)
      // A 404 is the ordinary answer for a session nobody has published a pack for - every
      // practice session, and any race before the runner has been pointed at it. That is not a
      // problem to report; the card simply has nothing to be. Anything else is worth showing.
      .catch((e) => e.name !== 'AbortError' && e.status !== 404 && setError(e.message))
    return () => controller.abort()
  }, [sessionKey])

  if (error) {
    return (
      <Card title="Qualifying result">
        <div className="empty">{error}</div>
      </Card>
    )
  }
  if (!result) return null

  const classified = result.rows.filter((row) => row.position != null)
  const unclassified = result.rows.filter((row) => row.position == null)

  return (
    <Card
      title="Qualifying result"
      info={advanced ? null : 'The qualifying order, not the starting grid: penalties applied afterwards are not included.'}
      right={<span className="small muted">
        {result.circuit}{advanced ? ` · session ${result.qualifyingSessionKey}` : ''}
      </span>}
    >
      {advanced && (
        <Notice kind="warning">
          <b>This is the qualifying classification, not the starting grid.</b> Grid penalties and
          pit-lane starts are decided afterwards and are not in this data, so the order below can
          differ from the one the cars actually line up in.
        </Notice>
      )}
      <ol className="quali-list">
        {classified.map((row) => (
          <li key={row.driverNumber}>
            <span className="q-pos">{row.position}</span>
            <span className="q-dot" style={{ background: row.colour || '#888' }} aria-hidden="true" />
            <span className="q-code">{row.code}</span>
            <span className="q-team small muted">{row.team}</span>
            <span className="q-time">{lapTime(row.best)}</span>
            <span className="q-gap small muted">{gap(row)}</span>
          </li>
        ))}
      </ol>
      {unclassified.length > 0 && (
        <p className="small muted track-caption">
          Not classified:{' '}
          {unclassified.map((row) => (advanced ? `${row.code} (${lapTime(row.best)})` : row.code)).join(', ')}
          {advanced && '. The timing gives these cars no position; it does not say why, and this page does not guess.'}
        </p>
      )}
      {advanced && (
        <p className="small muted track-caption">
          Times are each car&rsquo;s best, with the segment it was set in. A car knocked out in Q1 is
          measured against the Q1 leader, not against pole. Fetched once after qualifying ended
          ({new Date(result.fetchedAt).toLocaleString()}) and served from disk since — OpenF1 closes
          to unauthenticated callers during a session, which is exactly when this page is open.
        </p>
      )}
    </Card>
  )
}
