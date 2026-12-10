import { memo, useEffect, useLayoutEffect, useMemo, useRef } from 'react'
import { sampleField } from '../data/replay.js'

const WIDTH = 1100
const PAD = 58
// Circuits are not all the same shape - Miami is long and flat, Interlagos nearly square - so the
// canvas takes the aspect of whichever one is loaded instead of leaving half the frame empty.
const MIN_ASPECT = 1.0
const MAX_ASPECT = 2.6

/**
 * The centre line is fitted from telemetry: metres, arbitrary origin, y pointing up. SVG's y
 * points down, so it is flipped on the way in.
 */
function buildLayout(centreline) {
  const xs = centreline.map((p) => p[0])
  const ys = centreline.map((p) => p[1])
  const minX = Math.min(...xs), maxX = Math.max(...xs)
  const minY = Math.min(...ys), maxY = Math.max(...ys)
  const spanX = maxX - minX || 1
  const spanY = maxY - minY || 1
  const aspect = Math.min(MAX_ASPECT, Math.max(MIN_ASPECT, spanX / spanY))
  const height = Math.round(WIDTH / aspect)
  const scale = Math.min((WIDTH - 2 * PAD) / spanX, (height - 2 * PAD) / spanY)
  const offX = PAD + ((WIDTH - 2 * PAD) - spanX * scale) / 2
  const offY = PAD + ((height - 2 * PAD) - spanY * scale) / 2
  const project = (x, y) => [offX + (x - minX) * scale, height - (offY + (y - minY) * scale)]
  return {
    project, scale, height, aspect,
    path: centreline.map((p) => project(p[0], p[1]).join(',')).join(' '),
  }
}

/** Screen position and track normal a given distance along the lap. */
function pointAt(points, normals, distanceM, lapLength) {
  const wrapped = ((distanceM % lapLength) + lapLength) % lapLength
  const exact = (wrapped / lapLength) * points.length
  const i = Math.floor(exact) % points.length
  const j = (i + 1) % points.length
  const f = exact - Math.floor(exact)
  return {
    x: points[i][0] + (points[j][0] - points[i][0]) * f,
    y: points[i][1] + (points[j][1] - points[i][1]) * f,
    nx: normals[i][0],
    ny: normals[i][1],
  }
}

/**
 * The circuit itself. Never re-renders, and lives in its own SVG.
 *
 * Sharing one SVG with the cars meant that moving a car invalidated the whole layer and the
 * browser re-rasterised the entire 1070-point track every frame. Separate layers let it repaint
 * only the cars.
 */
const TrackSurface = memo(function TrackSurface({ path, height, startLine }) {
  return (
    <svg viewBox={`0 0 ${WIDTH} ${height}`} className="track-layer" aria-hidden="true">
      <polyline points={path} className="tm-verge" fill="none" />
      <polyline points={path} className="tm-surface" fill="none" />
      <polyline points={path} className="tm-centre" fill="none" />
      {startLine && (
        <g className="tm-start">
          <line x1={startLine.x1} y1={startLine.y1} x2={startLine.x2} y2={startLine.y2} />
          <g transform={`translate(${startLine.flagX},${startLine.flagY}) rotate(${startLine.angle})`}>
            <title>Start / finish line</title>
            <rect className="tm-flag-bg" x="-9" y="-9" width="18" height="18" rx="3" />
            {[0, 1, 2].map((row) => [0, 1, 2].map((col) => (
              (row + col) % 2 === 0
                ? <rect key={`${row}-${col}`} x={-9 + col * 6} y={-9 + row * 6} width="6" height="6" />
                : null
            )))}
          </g>
        </g>
      )}
    </svg>
  )
})

/**
 * Cars on the fitted centre line, animated imperatively.
 *
 * Car nodes are created once and then moved by writing `transform` straight onto them from a
 * requestAnimationFrame loop. Re-rendering through React at 60 Hz meant re-rendering the timing
 * tower and the chart with every frame, which is what made the replay flicker.
 *
 * OpenF1's feed does not say which side of the track a car is on - two cars level through an
 * overtake sit a median of 9 cm apart in it - so the sideways offset is derived from running
 * order among nearby cars. Progress along the track is measured; across it is a drawing
 * convention, and the caption says so.
 */
function TrackMap({ manifest, bufferRef, nowRef, selectedNumber, onSelect, onOrder, pitFlashes, onHover, compact = false }) {
  const layout = useMemo(() => (manifest ? buildLayout(manifest.centreline) : null), [manifest])
  const geometry = useMemo(() => {
    if (!layout || !manifest) return null
    const points = manifest.centreline.map(([x, y]) => layout.project(x, y))
    const normals = points.map((p, i) => {
      const q = points[(i + 1) % points.length]
      const dx = q[0] - p[0], dy = q[1] - p[1]
      const len = Math.hypot(dx, dy) || 1
      return [-dy / len, dx / len]
    })
    return { points, normals }
  }, [layout, manifest])

  // The start/finish line is where the fitted lap begins, drawn across the track.
  const startLine = useMemo(() => {
    if (!geometry) return null
    const [x, y] = geometry.points[0]
    const [nx, ny] = geometry.normals[0]
    const arm = 19
    const angle = (Math.atan2(ny, nx) * 180) / Math.PI
    return {
      x1: x + nx * arm, y1: y + ny * arm, x2: x - nx * arm, y2: y - ny * arm,
      flagX: x + nx * (arm + 13), flagY: y + ny * (arm + 13), angle,
    }
  }, [geometry])

  const carRefs = useRef(new Map())
  const lastOrder = useRef('')
  const lastEmit = useRef(0)
  const selectedRef = useRef(selectedNumber)
  const hoverRef = useRef(onHover)
  useEffect(() => { selectedRef.current = selectedNumber }, [selectedNumber])
  useEffect(() => { hoverRef.current = onHover }, [onHover])

  useLayoutEffect(() => {
    if (!manifest || !geometry || !bufferRef?.current) return undefined
    let raf = 0
    const lapLength = manifest.trackLengthM
    const draw = () => {
      const buffer = bufferRef.current
      if (buffer && buffer.loaded > 0) {
        const { field, ranked } = sampleField(manifest, buffer, nowRef.current)
        const leaderLap = ranked[0]?.lap ?? 1
        const leaderNumber = ranked[0]?.driverNumber

        // Fan cars apart only when they are genuinely close, so a battle stays readable.
        const offsets = new Map()
        let group = []
        const flush = () => {
          group.forEach((car, i) => offsets.set(car.driverNumber, (i - (group.length - 1) / 2) * 5.6))
          group = []
        }
        const byTrack = [...field].sort((a, b) => (a.distanceM % lapLength) - (b.distanceM % lapLength))
        byTrack.forEach((car) => {
          const previous = group[group.length - 1]
          const near = previous
            && Math.abs((car.distanceM % lapLength) - (previous.distanceM % lapLength)) < 34
          if (!near) flush()
          group.push(car)
        })
        flush()

        field.forEach((car) => {
          const node = carRefs.current.get(car.driverNumber)
          if (!node) return
          const p = pointAt(geometry.points, geometry.normals, car.distanceM, lapLength)
          const nudge = (offsets.get(car.driverNumber) || 0) * layout.scale
          const next = `translate(${(p.x + p.nx * nudge).toFixed(1)},${(p.y + p.ny * nudge).toFixed(1)})`
          // Skip the write when nothing moved: an unchanged setAttribute still dirties the layer.
          if (node.dataset.at !== next) {
            node.setAttribute('transform', next)
            node.dataset.at = next
          }
          const isSelected = car.driverNumber === selectedRef.current
          if (isSelected !== node.classList.contains('sel')) node.classList.toggle('sel', isSelected)
          const isLeader = car.driverNumber === leaderNumber
          if (isLeader !== node.classList.contains('leader')) node.classList.toggle('leader', isLeader)
          // Once cars are a lap apart, position alone no longer says who is ahead, so a lapped
          // car carries how far down it is.
          const down = Math.max(0, leaderLap - car.lap)
          const label = down > 0 ? `-${down}` : ''
          if (node.dataset.down !== label) {
            node.dataset.down = label
            node.classList.toggle('lapped', down > 0)
            const badge = node.querySelector('.lap-down')
            if (badge) badge.textContent = label
          }
        })

        // While the field is bunched, a few centimetres flip the order every frame. Report a
        // change only when it has held for a moment, and never more than a few times a second:
        // each report re-renders the panel and the lap-driven parts of the page.
        const key = ranked.slice(0, 8).map((c) => c.driverNumber).join(',')
        const now = performance.now()
        // Report when the order changes, but no more than a few times a second. The heartbeat
        // covers a standing start, where the order never changes and one missed first emit would
        // leave the panel reading "waiting for positions" for as long as the race is paused.
        const changed = key !== lastOrder.current && now - lastEmit.current > 400
        if (changed || now - lastEmit.current > 2000) {
          lastOrder.current = key
          lastEmit.current = now
          onOrder?.(ranked)
        }
      }
      raf = requestAnimationFrame(draw)
    }
    raf = requestAnimationFrame(draw)
    return () => cancelAnimationFrame(raf)
  }, [manifest, geometry, bufferRef, nowRef, layout, onOrder])

  if (!layout || !manifest) return <div className="empty">No track geometry for this race.</div>

  return (
    <div className={`track-map${selectedNumber ? ' focused' : ''}${compact ? ' compact' : ''}`}
      style={{ aspectRatio: `${WIDTH} / ${layout.height}` }}>
      <TrackSurface path={layout.path} height={layout.height} startLine={startLine} />
      <svg viewBox={`0 0 ${WIDTH} ${layout.height}`} className="car-layer" role="img"
        aria-label="Car positions on track">
        {manifest.drivers.map((driver) => (
          <g
            key={driver.driverNumber}
            ref={(node) => {
              if (node) carRefs.current.set(driver.driverNumber, node)
              else carRefs.current.delete(driver.driverNumber)
            }}
            className={`car${pitFlashes?.has(driver.driverNumber) ? ' pitting' : ''}`}
            onClick={() => onSelect?.(driver)}
            onMouseEnter={() => hoverRef.current?.(driver)}
            onMouseLeave={() => hoverRef.current?.(null)}
            onFocus={() => hoverRef.current?.(driver)}
            onBlur={() => hoverRef.current?.(null)}
            tabIndex={0}
            role="button"
            aria-label={`${driver.code}, ${driver.team}`}
          >
            <circle className="hit" r="20" />
            <circle className="halo" r="19" fill={driver.colour || '#888'} />
            <circle className="leader-ring" r="17.5" fill="none" />
            <circle className="dot" r="13" fill={driver.colour || '#888'} />
            <text className="car-code" y="4.4">{driver.code}</text>
            <text className="lap-down" y="-18" />
            {pitFlashes?.has(driver.driverNumber) && (
              <g className="pit-mark">
                <circle className="pit-ring" r="21" fill="none" />
                <text className="pit-label" y="-30">PIT</text>
              </g>
            )}
          </g>
        ))}
      </svg>
    </div>
  )
}

// Memoised: the replay clock re-renders its parent several times a second, and this
// subtree must not be rebuilt each time.
export default memo(TrackMap)
