// LEGACY (first wireframe): only used by ChatPanel / AskAI, which are no longer routed.
// PLACEHOLDER for the LLM explainer.
// The real version will send { question, race facts at lap L, model attributions at lap L }
// to the backend (/api/explain), which prompts an LLM (for example Gemini) grounded only in
// that context. Here we template answers from the mock simulation so the UX can be tested.
import { DRIVER_MAP } from './mock.js'

const p = (v) => `${Math.round(v * 100)}%`

export const SUGGESTIONS = ['Why the change?', 'Tyre impact', 'Safety Car effect', 'Podium odds', 'Pit strategy', 'Weather effect']

// Pick a template by keywords (tyre, safety car, pit, weather, podium); default explains why it changed
export function answer(question, { sim, lap, driver, mode }) {
  const q = question.toLowerCase()
  const s = sim.laps[lap]
  const prev = sim.laps[Math.max(0, lap - 1)]
  const d = DRIVER_MAP[driver]
  const row = s.standings.find((r) => r.code === driver)
  const leader = s.standings[0]
  const simple = mode === 'new'
  const sources = [`Race facts up to lap ${lap}`]
  const topWin = [...s.standings].filter((r) => !r.dnf).sort((a, b) => s.probs[b.code].win - s.probs[a.code].win)

  if (lap === 0 && !q.includes('podium')) {
    sources.push('Pre race model features')
    return {
      text: `The race hasn't started yet, so this is the pre race forecast. ${topWin[0].code} is the favourite at ${p(s.probs[topWin[0].code].win)}, mostly because of grid position (P${topWin[0].gridPos}) and qualifying pace. ${
        simple ? 'Starting near the front matters a lot because passing is hard.' : 'Grid position carries the largest global attribution (about 31%), followed by quali gap to pole.'
      } Press play in the replay to watch the forecast update lap by lap.`,
      sources,
    }
  }

  if (q.includes('tyre') || q.includes('tire')) {
    sources.push('Tyre stint data', 'Attribution: tyre age vs field')
    const top = s.standings.slice(0, 3)
    return {
      text: `Top 3 tyres on lap ${lap}: ${top.map((r) => `${r.code} on ${r.compound} (${r.tyreAge} laps)`).join(', ')}. ${
        simple
          ? 'Older tyres grip less, so drivers on fresh rubber can lap faster and close gaps.'
          : 'The model adds expected degradation over the remaining laps, so an old set counts against a driver even before they lose time on track.'
      } For ${driver}, tyre age is currently ${row.tyreAge > 15 ? 'a drag on' : 'not hurting'} the prediction.`,
      sources,
    }
  }

  if (q.includes('safety') || q.includes(' sc')) {
    sources.push('Track status feed')
    const scLaps = sim.laps.filter((x) => x.lap <= lap && x.track === 'SC').map((x) => x.lap)
    if (!scLaps.length) return { text: `No Safety Car so far (through lap ${lap}). When one comes out, the field bunches up, so leaders lose their gap and cars behind gain win probability. Pit stops also become cheaper (about 11s instead of 22s).`, sources }
    return {
      text: `The Safety Car ran on lap${scLaps.length > 1 ? 's' : ''} ${scLaps[0]} to ${scLaps[scLaps.length - 1]}. It erased the gaps between cars, so the leader's cushion disappeared and ${simple ? 'the race basically restarted' : 'the forecast uncertainty (sigma) jumped'}. Several drivers used it for a cheap pit stop. You can see the effect as the yellow band on the chart.`,
      sources,
    }
  }

  if (q.includes('pit') || q.includes('strategy')) {
    sources.push('Pit stop log')
    const stops = sim.laps.slice(1, lap + 1).flatMap((x) => x.events.filter((e) => e.type === 'pit').map((e) => `L${x.lap} ${e.text}`))
    return {
      text: stops.length
        ? `${stops.length} pit stops so far. Most recent: ${stops.slice(-4).join('; ')}. ${driver} has stopped ${row.stops} time${row.stops === 1 ? '' : 's'}. ${
            simple ? 'A stop costs about 22 seconds but gives fresh tyres.' : 'The model still charges drivers for stops they are expected to make, so a driver who has already stopped can look stronger than their track position.'
          }`
        : `Nobody has pitted yet. The model expects most drivers to stop around lap ${Math.round(sim.race.laps * 0.45)}, and each planned stop costs roughly 22 seconds in its projection.`,
      sources,
    }
  }

  if (q.includes('weather') || q.includes('rain')) {
    sources.push('Weather feed')
    return {
      text: s.rain
        ? `It's raining on lap ${lap} (track ${s.weather.trackTemp}°C). Drivers still on slicks lose several seconds a lap until they switch to intermediates, so the timing of that stop is the key swing factor right now.`
        : `Dry on lap ${lap}: air ${s.weather.airTemp}°C, track ${s.weather.trackTemp}°C. ${sim.race.rain ? 'Rain is part of this race, which is why uncertainty stays higher than usual.' : 'No rain expected in this race, so pace and strategy dominate.'}`,
      sources,
    }
  }

  if (q.includes('podium')) {
    const pod = [...s.standings].filter((r) => !r.dnf).sort((a, b) => s.probs[b.code].podium - s.probs[a.code].podium).slice(0, 5)
    return { text: `Podium chances at ${lap === 0 ? 'the start' : `lap ${lap}`}: ${pod.map((r) => `${r.code} ${p(s.probs[r.code].podium)}`).join(', ')}.`, sources }
  }

  // default: "why did it change"
  const delta = s.probs[driver].win - prev.probs[driver].win
  const f = (s.attributions[driver] || []).slice().sort((a, b) => Math.abs(b.value) - Math.abs(a.value))
  sources.push(`Model attributions for ${driver}, lap ${lap}`)
  const main = f[0]
  return {
    text: `${d.name} is P${row.pos} with a ${p(s.probs[driver].win)} chance to win (${delta >= 0 ? 'up' : 'down'} ${Math.abs(delta * 100).toFixed(1)} points from last lap). ${
      main ? `The biggest factor was "${main.name}" (${main.value >= 0 ? '+' : ''}${(main.value * 100).toFixed(1)} pts).` : ''
    } ${row.pos > 1 ? `They are ${row.gap?.toFixed(1)}s behind ${leader.code}.` : 'They are leading the race.'} ${
      simple ? 'Ask about tyres, pit stops or the Safety Car to dig deeper.' : `Current tyre: ${row.compound}, ${row.tyreAge} laps old; ${row.stops} stop(s) made.`
    }`,
    sources,
  }
}
