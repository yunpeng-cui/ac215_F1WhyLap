import { memo, useEffect, useRef, useState } from 'react'
import { pct } from './ui.jsx'

const ROW = 38

/**
 * The top of the field, ordered by distance travelled.
 *
 * Rows keep a fixed DOM position and are moved with a CSS transform, so a place change slides
 * rather than jumping - and so a re-order does not re-create the list. The arrow marks who gained
 * or lost since the last change, which is the thing worth noticing in a replay.
 */
function RunningOrder({ order, count = 5, selectedNumber, onSelect, lap }) {
  const [moves, setMoves] = useState(new Map())
  const previous = useRef(new Map())
  const timer = useRef(0)

  useEffect(() => {
    if (!order?.length) return
    const next = new Map(order.map((car) => [car.driverNumber, car.position]))
    const changed = new Map()
    next.forEach((position, number) => {
      const was = previous.current.get(number)
      if (was != null && was !== position) changed.set(number, was - position)
    })
    previous.current = next
    if (changed.size) {
      setMoves(changed)
      clearTimeout(timer.current)
      timer.current = setTimeout(() => setMoves(new Map()), 2600)
    }
    return () => clearTimeout(timer.current)
  }, [order])

  if (!order?.length) return <div className="empty">Waiting for positions…</div>
  const shown = order.slice(0, count)

  return (
    <>
      {/* The position is where the car is right now; the probability is from the last lap the
          model scored. Saying so is the difference between a label and a claim. */}
      <div className="order-legend">
        <span>Pos</span>
        <span>Driver</span>
        <span>{lap ? `Win · lap ${lap}` : 'Win'}</span>
      </div>
      <div className="running-order" style={{ height: count * ROW }}>
      {shown.map((car) => {
        const move = moves.get(car.driverNumber)
        return (
          <button
            key={car.driverNumber}
            type="button"
            className={`order-row${car.driverNumber === selectedNumber ? ' sel' : ''}`}
            style={{ transform: `translateY(${(car.position - 1) * ROW}px)` }}
            onClick={() => onSelect?.(car)}
          >
            <span className="order-pos">{car.position}</span>
            <span className="order-bar" style={{ background: car.colour }} />
            <span className="order-code">{car.code}</span>
            <span className="order-team">{car.team}</span>
            <span className="order-prob">
              {car.winProbability == null ? '' : pct(car.winProbability, 0)}
              {car.position <= 3 && car.winDelta != null && (
                <small className={car.winDelta >= 0 ? 'up' : 'down'}>
                  {car.winDelta >= 0 ? '+' : ''}{(car.winDelta * 100).toFixed(1)}pp
                </small>
              )}
            </span>
            {move ? (
              <span className={`order-move ${move > 0 ? 'up' : 'down'}`}>
                {move > 0 ? '▲' : '▼'}{Math.abs(move)}
              </span>
            ) : <span className="order-move" />}
          </button>
        )
      })}
      </div>
    </>
  )
}

// Memoised: the replay clock re-renders its parent several times a second, and this
// subtree must not be rebuilt each time.
export default memo(RunningOrder)
