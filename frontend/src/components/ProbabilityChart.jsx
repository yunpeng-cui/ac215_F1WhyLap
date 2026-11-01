import { memo } from 'react'

const WIDTH = 760
const HEIGHT = 260
const LEFT = 46
// Wide enough for a three-letter code past the end of the line. Without the room the tags fall
// outside the viewBox and are clipped away exactly when the race is most worth reading.
const RIGHT = 48
const TOP = 16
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
}) {
  const span = Math.max(totalLaps || 0, throughLap || 0, 1)
  const x = (lap) => LEFT + (Math.min(lap, span) / span) * (WIDTH - LEFT - RIGHT)
  const y = (value) => TOP + (1 - value) * (HEIGHT - TOP - BOTTOM)

  if (!series.length) {
    return <div className="empty">No lap has been completed by the whole field yet.</div>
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

  return (
    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} className="chart prob-chart" role="img"
      aria-label={`${metric} probability by lap, through lap ${throughLap}`}>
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
          style={{ fill: tag.colour }}
          onClick={() => onSelect?.(tag.driverId)}>{tag.label}</text>
      ))}
      <text x={LEFT} y={HEIGHT - 12} textAnchor="middle" className="axis">lap</text>
    </svg>
  )
}

export default memo(ProbabilityChartInner)
