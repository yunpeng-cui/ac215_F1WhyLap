import { memo, useEffect, useRef, useState } from 'react'

const WIDTH = 760
const HEIGHT = 260
const LEFT = 46
// Wide enough for a three-letter code past the end of the line. Without the room the tags fall
// outside the viewBox and are clipped away exactly when the race is most worth reading.
const RIGHT = 48
const TOP = 26
const BOTTOM = 32
// Two cars on the same team share a colour, so the code is the only thing telling them apart and
// it must never be hidden under another one.
const TAG_GAP = 12

// Model colours are only used when one car is in focus and the three models are the subject. In
// the ordinary view the colour belongs to the team, because there the subject is which car.
export const MODEL_COLOURS = {
  condlogit: '#5aa9e6',
  lightgbm: '#f2a541',
  ebm: '#a78bfa',
  logreg: '#6b7280',
  // The replay names the same models by their artifact id, because there a model is a stored
  // backtest rather than something fitted at startup. The same model gets the same colour in
  // both views, or a viewer moving between them has to re-learn the key.
  'inrace-condlogit-f0f1-v0.4': '#5aa9e6',
  'inrace-lightgbm-f0f1-v0.4': '#f2a541',
  'inrace-ebm-f0f1-v0.4': '#a78bfa',
  'inrace-logreg-f0f1-v0.4': '#6b7280',
  'inrace-logreg-v0.2': '#b0b5bf',
}

export const modelColour = (id) => MODEL_COLOURS[id] || '#8b94a7'

/**
 * Probability against lap number: several cars under one model, or one car under several models.
 *
 * A step function, not a line: the model produces one number per completed lap and nothing in
 * between, so a sloped segment would draw values it never produced.
 *
 * The x axis is the *scheduled* race distance rather than the laps run so far. An axis that grows
 * with the race rescales the whole curve on every lap, so the same history has a different shape
 * at lap 20 than at lap 50 - which is exactly the bug this page had on its time axis. A fixed
 * axis costs some empty space early on and keeps the shape honest.
 *
 * All three models are drawn in both views. In the by-car view the two that are not selected are
 * drawn thin and faint in the same team colour, so the spread around a car's line *is* the
 * disagreement between the models - visible without having to switch to see it. Switching models
 * changes which one is solid; it never changes what was computed, because every tick scores all
 * three.
 */
function ProbabilityChartInner({
  series, metric, models, activeModel, byModel, totalLaps, throughLap, selectedId, onSelect,
  inspectLap, onLapClick, moments,
}) {
  const [hover, setHover] = useState(null)
  const svgRef = useRef(null)
  const span = Math.max(totalLaps || 0, throughLap || 0, 1)
  // On a phone the chart keeps a readable width and its container scrolls sideways (styles.css).
  // Keep the newest lap in view as the race moves, rather than leaving the reader at lap 1 while
  // the lines grow off-screen. Nothing happens where the chart fits.
  useEffect(() => {
    const box = svgRef.current?.parentElement
    if (!box || box.scrollWidth <= box.clientWidth + 1) return
    const at = ((LEFT + (Math.min(throughLap || 0, span) / span) * (WIDTH - LEFT - RIGHT)) / WIDTH) * box.scrollWidth
    box.scrollLeft = Math.max(0, at - box.clientWidth * 0.7)
  }, [throughLap, span])
  const x = (lap) => LEFT + (Math.min(lap, span) / span) * (WIDTH - LEFT - RIGHT)
  const y = (value) => TOP + (1 - value) * (HEIGHT - TOP - BOTTOM)

  if (!series.length) {
    return <div className="empty">No lap has been completed by the whole field yet.</div>
  }

  // Which lap a pointer is over, from the SVG's own coordinate system so it holds at any size.
  // Only laps already drawn answer: the future region is not a place to look at.
  const lapAt = (event) => {
    const svg = event.currentTarget.ownerSVGElement || event.currentTarget
    const matrix = svg.getScreenCTM?.()
    if (!matrix) return null
    const point = new DOMPoint(event.clientX, event.clientY).matrixTransform(matrix.inverse())
    const lap = Math.floor(((point.x - LEFT) / (WIDTH - LEFT - RIGHT)) * span)
    return lap >= 1 && lap <= (throughLap || 0) ? lap : null
  }

  // Which numbers a given car-and-model pair contributes. A model with no array of its own - the
  // single-model fallback, or a target only one model produces - falls back to the plain series,
  // so the chart degrades to one honest line rather than drawing nothing.
  const valuesFor = (driver, model) => {
    const plain = metric === 'win' ? driver.win : driver.podium
    if (!model) return plain
    const by = metric === 'win' ? driver.winBy : driver.podiumBy
    return by?.[model] || plain
  }

  const drawn = models?.length ? models : [null]
  const lines = []
  series.forEach((driver) => {
    drawn.forEach((model) => {
      const values = valuesFor(driver, model)
      if (!values?.length) return
      const points = []
      driver.laps.forEach((lap, i) => {
        const next = i + 1 < driver.laps.length ? driver.laps[i + 1] : lap + 1
        points.push(`${x(lap).toFixed(1)},${y(values[i]).toFixed(1)}`)
        points.push(`${x(next).toFixed(1)},${y(values[i]).toFixed(1)}`)
      })
      const lastLap = driver.laps.at(-1) ?? 0
      lines.push({
        key: `${driver.driverId}:${model || 'only'}`,
        driverId: driver.driverId,
        code: driver.code,
        model,
        // In the by-model view every line is a model and is drawn in that model's colour; in the
        // by-car view every line is a car, and the models are the spread around it.
        colour: byModel ? modelColour(model) : driver.colour || '#888',
        lead: byModel || !model || model === activeModel,
        label: byModel ? model : driver.code,
        points: points.join(' '),
        endX: x(lastLap + 1),
        endY: y(values.at(-1) ?? 0),
      })
    })
  })

  // Codes sitting on top of each other say nothing, and at the end of a race the whole midfield
  // lands on 0%. Shift them apart from the top down, keeping their order.
  const tags = lines
    .filter((line) => line.lead)
    .map((line) => ({
      key: line.key,
      driverId: line.driverId,
      label: line.label,
      colour: line.colour,
      y: line.endY,
      x: Math.min(line.endX + 7, WIDTH - RIGHT + 6),
    }))
    .sort((a, b) => a.y - b.y)
  for (let i = 1; i < tags.length; i += 1) {
    if (tags[i].y - tags[i - 1].y < TAG_GAP) tags[i].y = tags[i - 1].y + TAG_GAP
  }
  // Spreading only downwards walks the stack off the bottom of the viewBox, which is exactly what
  // happens late in a race when the whole midfield is pinned to 0% and every tag starts from the
  // same y. The leader's tag is usually at the very top, so there is no headroom to shift the
  // whole stack into either: it has to be pushed back up from the bottom instead.
  if (tags.length) {
    tags[tags.length - 1].y = Math.min(tags.at(-1).y, HEIGHT - BOTTOM)
    for (let i = tags.length - 2; i >= 0; i -= 1) {
      if (tags[i + 1].y - tags[i].y < TAG_GAP) tags[i].y = tags[i + 1].y - TAG_GAP
    }
  }

  const ticks = metric === 'win' ? [0, 0.25, 0.5, 0.75, 1] : [0, 0.5, 1]
  const lapTicks = []
  const stepLaps = span > 60 ? 10 : span > 30 ? 5 : 2
  for (let lap = stepLaps; lap <= span; lap += stepLaps) lapTicks.push(lap)

  // Selection dims the other cars. In the by-model view every line is the same car, so there is
  // nothing to dim and the selection says nothing.
  const klass = (line) => {
    const dim = !byModel && selectedId && selectedId !== line.driverId
    return `pc-line${line.lead ? '' : ' faint'}${dim ? ' muted' : ''}${
      !byModel && selectedId === line.driverId ? ' on' : ''}`
  }

  const edge = throughLap > 0 ? x(Math.min(throughLap + 1, span)) : LEFT
  return (
    <svg ref={svgRef} viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="chart prob-chart" role="img"
      aria-label={`${metric} probability by lap, through lap ${throughLap}`}>
      <defs>
        <pattern id="pc-hatch" width="6" height="6" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <line x1="0" y1="0" x2="0" y2="6" className="pc-hatch-line" />
        </pattern>
      </defs>
      {/* The laps still to run: an honest blank, hatched so it does not read as "zero". */}
      {throughLap < span && edge < WIDTH - RIGHT && (
        <g>
          <rect x={edge} y={TOP} width={WIDTH - RIGHT - edge} height={HEIGHT - TOP - BOTTOM} className="pc-future" />
          {WIDTH - RIGHT - edge > 90 && (
            <text x={(edge + WIDTH - RIGHT) / 2} y={TOP + 14} textAnchor="middle" className="pc-future-label">not yet run</text>
          )}
        </g>
      )}
      {onLapClick && (
        <rect x={LEFT} y={TOP} width={Math.max(0, edge - LEFT)} height={HEIGHT - TOP - BOTTOM} className="pc-plot"
          onMouseMove={(event) => setHover(lapAt(event))} onMouseLeave={() => setHover(null)}
          onClick={(event) => { const lap = lapAt(event); if (lap) onLapClick(lap === throughLap ? null : lap) }}>
          <title>Select a lap to read why the model moved there</title>
        </rect>
      )}
      {(moments || []).filter((m) => m.lap <= throughLap).map((m, i, all) => {
        const prev = all[i - 1]
        const high = prev && x(m.lap) - x(prev.lap) < 70 && i % 2 === 1
        const mx = x(m.lap + 0.5)
        return (
          <g key={m.lap} className="pc-moment" aria-hidden="true">
            <line x1={mx} x2={mx} y1={high ? TOP - 12 : TOP - 2} y2={HEIGHT - BOTTOM} />
            <text x={mx + 3} y={high ? TOP - 14 : TOP - 4}>L{m.lap} {m.code} {m.delta >= 0 ? '+' : '−'}{Math.abs(m.delta * 100).toFixed(0)}</text>
          </g>
        )
      })}
      {ticks.map((tick) => (
        <g key={tick}>
          <line x1={LEFT} x2={WIDTH - RIGHT} y1={y(tick)} y2={y(tick)} className="grid" />
          <text x={LEFT - 6} y={y(tick) + 4} textAnchor="end" className="axis">{tick * 100}%</text>
        </g>
      ))}
      {lapTicks.map((lap) => (
        <text key={lap} x={x(lap)} y={HEIGHT - 12} textAnchor="middle" className="axis">{lap}</text>
      ))}
      {/* Where the settled history ends. The curve stops short of the current lap on purpose,
          because the newest laps are still being completed by the back of the field. */}
      {throughLap > 0 && throughLap < span && (
        <line className="chart-edge" x1={x(throughLap + 1)} x2={x(throughLap + 1)} y1={TOP} y2={HEIGHT - BOTTOM} />
      )}
      {/* The faint models first, so a solid line is never buried under one of its own neighbours. */}
      {[...lines].sort((a, b) => Number(a.lead) - Number(b.lead)).map((line) => (
        <g
          key={line.key}
          className={klass(line)}
          onClick={() => onSelect?.(line.driverId)}
          role="button"
          tabIndex={line.lead ? 0 : -1}
          onKeyDown={(event) => { if (event.key === 'Enter') onSelect?.(line.driverId) }}
          aria-label={byModel ? `${line.code}, ${line.model}` : line.code}
        >
          {line.lead && <polyline points={line.points} fill="none" className="pc-hit" />}
          <polyline points={line.points} fill="none" style={{ stroke: line.colour }} />
          {line.lead && <circle cx={line.endX} cy={line.endY} r="3.5" style={{ fill: line.colour }} />}
        </g>
      ))}
      {tags.map((tag) => (
        <text key={tag.key} x={tag.x} y={tag.y + 4}
          className={`pc-tag ${!byModel && selectedId && selectedId !== tag.driverId ? 'muted' : ''}`}
          style={{ '--tag': tag.colour }}
          onClick={() => onSelect?.(tag.driverId)}>{tag.label}</text>
      ))}
      {inspectLap ? <line className="pc-inspect" x1={x(inspectLap + 0.5)} x2={x(inspectLap + 0.5)} y1={TOP} y2={HEIGHT - BOTTOM} /> : null}
      {hover ? <line className="pc-hover" x1={x(hover + 0.5)} x2={x(hover + 0.5)} y1={TOP} y2={HEIGHT - BOTTOM} /> : null}
      <text x={LEFT} y={HEIGHT - 12} textAnchor="middle" className="axis">lap</text>
    </svg>
  )
}

export default memo(ProbabilityChartInner)
