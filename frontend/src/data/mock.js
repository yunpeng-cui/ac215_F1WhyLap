// MOCK DATA ONLY.
// LEGACY: data source of the first wireframe. Current pages read real predictions from the API;
// only the legacy files (ProbChart, ChatPanel, chat.js, AskAI) still import this.
// Everything here is synthetic and exists so the wireframe has something to render.
// In the real system these values come from the FastF1 / OpenF1 pipeline and the
// trained models, served by the backend API (see README: "Planned API contracts").

// 2024 grid with a hidden 'strength' that drives simulated pace
export const DRIVERS = [
  { code: 'VER', name: 'Max Verstappen', team: 'Red Bull Racing', color: '#3671C6', strength: 0.97 },
  { code: 'PER', name: 'Sergio Perez', team: 'Red Bull Racing', color: '#3671C6', strength: 0.85 },
  { code: 'LEC', name: 'Charles Leclerc', team: 'Ferrari', color: '#E8002D', strength: 0.92 },
  { code: 'SAI', name: 'Carlos Sainz', team: 'Ferrari', color: '#E8002D', strength: 0.9 },
  { code: 'NOR', name: 'Lando Norris', team: 'McLaren', color: '#FF8000', strength: 0.94 },
  { code: 'PIA', name: 'Oscar Piastri', team: 'McLaren', color: '#FF8000', strength: 0.9 },
  { code: 'HAM', name: 'Lewis Hamilton', team: 'Mercedes', color: '#27F4D2', strength: 0.88 },
  { code: 'RUS', name: 'George Russell', team: 'Mercedes', color: '#27F4D2', strength: 0.89 },
  { code: 'ALO', name: 'Fernando Alonso', team: 'Aston Martin', color: '#229971', strength: 0.8 },
  { code: 'STR', name: 'Lance Stroll', team: 'Aston Martin', color: '#229971', strength: 0.72 },
  { code: 'GAS', name: 'Pierre Gasly', team: 'Alpine', color: '#0093CC', strength: 0.71 },
  { code: 'OCO', name: 'Esteban Ocon', team: 'Alpine', color: '#0093CC', strength: 0.7 },
  { code: 'ALB', name: 'Alexander Albon', team: 'Williams', color: '#64C4FF', strength: 0.7 },
  { code: 'SAR', name: 'Logan Sargeant', team: 'Williams', color: '#64C4FF', strength: 0.6 },
  { code: 'TSU', name: 'Yuki Tsunoda', team: 'RB', color: '#6692FF', strength: 0.73 },
  { code: 'RIC', name: 'Daniel Ricciardo', team: 'RB', color: '#6692FF', strength: 0.7 },
  { code: 'HUL', name: 'Nico Hulkenberg', team: 'Haas', color: '#B6BABD', strength: 0.72 },
  { code: 'MAG', name: 'Kevin Magnussen', team: 'Haas', color: '#B6BABD', strength: 0.66 },
  { code: 'BOT', name: 'Valtteri Bottas', team: 'Kick Sauber', color: '#52E252', strength: 0.64 },
  { code: 'ZHO', name: 'Zhou Guanyu', team: 'Kick Sauber', color: '#52E252', strength: 0.6 },
]

export const DRIVER_MAP = Object.fromEntries(DRIVERS.map((d) => [d.code, d]))

// 4 sample races: laps, Safety Car windows [from, to], rain window, overtaking ease (Monaco 0.08)
export const RACES = [
  { id: '2024-bahrain', name: 'Bahrain Grand Prix', season: 2024, round: 1, circuit: 'Sakhir', laps: 57, seed: 11, sc: [[18, 21]], rain: null, overtaking: 0.75, airTemp: 19, trackTemp: 27 },
  { id: '2024-monaco', name: 'Monaco Grand Prix', season: 2024, round: 8, circuit: 'Monte Carlo', laps: 78, seed: 23, sc: [[1, 3]], rain: null, overtaking: 0.08, airTemp: 21, trackTemp: 42 },
  { id: '2024-british', name: 'British Grand Prix', season: 2024, round: 12, circuit: 'Silverstone', laps: 52, seed: 37, sc: [], rain: [19, 30], overtaking: 0.7, airTemp: 16, trackTemp: 24 },
  { id: '2024-saopaulo', name: 'Sao Paulo Grand Prix', season: 2024, round: 21, circuit: 'Interlagos', laps: 69, seed: 51, sc: [[28, 32], [42, 44]], rain: [1, 69], overtaking: 0.65, airTemp: 17, trackTemp: 19 },
]

export const PRE_RACE_FEATURES = [
  { name: 'Grid position', value: 0.31 },
  { name: 'Quali gap', value: 0.22 },
  { name: 'Team form', value: 0.15 },
  { name: 'Driver form', value: 0.11 },
  { name: 'Circuit', value: 0.08 },
  { name: 'Weather', value: 0.07 },
  { name: 'Practice pace', value: 0.04 },
  { name: 'Reliability', value: 0.02 },
]

// ---------- deterministic RNG helpers ----------
// Seeded random generator: the same race always replays identically
function mulberry32(a) {
  return function () {
    a |= 0
    a = (a + 0x6d2b79f5) | 0
    let t = Math.imul(a ^ (a >>> 15), 1 | a)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}
// Standard normal noise (Box Muller transform)
function gauss(rng) {
  const u = Math.max(rng(), 1e-9)
  const v = rng()
  return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * v)
}

// Tyre time loss per lap of tyre age, by compound
const DEG = { SOFT: 0.085, MEDIUM: 0.055, HARD: 0.035, INTER: 0.05, WET: 0.04 }
const inRanges = (lap, ranges) => ranges.some(([a, b]) => lap >= a && lap <= b)

// ---------- replay simulator (stand in for real FastF1 laps) ----------
export function simulateRace(race) {
  const rng = mulberry32(race.seed)
  const N = race.laps
  const isRain = (l) => race.rain && l >= race.rain[0] && l <= race.rain[1]

  // qualifying -> grid
  const grid = DRIVERS.map((d) => ({ ...d, q: d.strength + gauss(rng) * 0.025 }))
    .sort((a, b) => b.q - a.q)
    .map((d, i) => ({ code: d.code, gridPos: i + 1 }))
  const gridPos = Object.fromEntries(grid.map((g) => [g.code, g.gridPos]))

  // model's noisy belief of each driver's pace (it never sees true strength)
  const belief = Object.fromEntries(DRIVERS.map((d) => [d.code, d.strength + gauss(rng) * 0.02]))

  // common random numbers: the same noise draws are reused every lap, so curves are smooth
  const Z = Array.from({ length: S }, () => DRIVERS.map(() => gauss(rng)))

  const startCompound = isRain(1) ? 'INTER' : null
  const st = {}
  DRIVERS.forEach((d) => {
    const twoStop = rng() < 0.45
    const plan = twoStop
      ? [Math.round(N * 0.3 + gauss(rng) * 2), Math.round(N * 0.65 + gauss(rng) * 2)]
      : [Math.round(N * 0.45 + gauss(rng) * 3)]
    st[d.code] = {
      cum: (gridPos[d.code] - 1) * 0.35,
      compound: startCompound || (gridPos[d.code] <= 10 ? (rng() < 0.6 ? 'SOFT' : 'MEDIUM') : rng() < 0.5 ? 'MEDIUM' : 'HARD'),
      age: gridPos[d.code] <= 10 ? 3 : 1,
      stops: 0,
      plan,
      twoStop,
      dnf: false,
    }
  })

  // Per lap: events, pit stops, lap times, new order, then a snapshot with the model's probabilities
  const laps = []
  let prevOrder = grid.map((g) => g.code)
  let prevLeader = prevOrder[0]

  // lap 0 = pre race snapshot
  laps.push(snapshot(0, prevOrder, st, 'GREEN', false, [], race, belief, Z, N, gridPos))

  for (let l = 1; l <= N; l++) {
    const sc = inRanges(l, race.sc)
    const rain = isRain(l)
    const events = []
    if (sc && !inRanges(l - 1, race.sc)) events.push({ type: 'sc', text: `Safety Car deployed` })
    if (!sc && inRanges(l - 1, race.sc) && l > 1) events.push({ type: 'sc', text: `Safety Car in: racing resumes` })
    if (race.rain && l === race.rain[0] && l > 1) events.push({ type: 'weather', text: 'Rain starts falling: crossover to intermediates' })
    if (race.rain && l === race.rain[1] + 1) events.push({ type: 'weather', text: 'Track drying: slicks are the faster tyre again' })

    // retirement (rare)
    if (l > 5 && rng() < 0.012) {
      const alive = prevOrder.filter((c) => !st[c].dnf)
      const c = alive[Math.floor(rng() * alive.length)]
      st[c].dnf = true
      events.push({ type: 'dnf', text: `${c} retires (mechanical)`, code: c })
    }

    const pitted = new Set()
    prevOrder.forEach((c, idx) => {
      const s = st[c]
      if (s.dnf) return
      const d = DRIVER_MAP[c]
      const wrongTyre = rain ? !['INTER', 'WET'].includes(s.compound) : ['INTER', 'WET'].includes(s.compound)
      let pit = s.plan.includes(l) || (wrongTyre && rng() < 0.55) || (sc && s.age > N * 0.25 && rng() < 0.5)
      if (l === N) pit = false
      // two stoppers run softer tyres harder, which offsets the extra stop
      let lt = 90 + (1 - d.strength) * 3.2 - (s.twoStop ? TWO_STOP_GAIN : 0) + DEG[s.compound] * s.age + gauss(rng) * 0.25
      if (rain) lt += 7
      if (wrongTyre) lt += 6
      if (sc) lt = 118 + gauss(rng) * 0.1
      if (pit) {
        lt += sc ? 11 : 22
        const from = s.compound
        s.compound = rain ? 'INTER' : l > N * 0.55 ? 'HARD' : s.compound === 'HARD' ? 'MEDIUM' : 'HARD'
        if (!rain && from === s.compound) s.compound = 'MEDIUM'
        s.age = 0
        s.stops += 1
        s.plan = s.plan.filter((p) => p > l)
        pitted.add(c)
        events.push({ type: 'pit', text: from === s.compound ? `${c} pits: fresh ${from}` : `${c} pits: ${from} to ${s.compound}`, code: c })
      }
      s.age += 1
      s.cum += lt
    })

    // order by time, then apply "hard to pass" filter
    let order = prevOrder.filter((c) => !st[c].dnf).sort((a, b) => st[a].cum - st[b].cum)
    if (!sc) {
      for (let i = 1; i < prevOrder.length; i++) {
        const behind = prevOrder[i]
        const ahead = prevOrder[i - 1]
        if (st[behind].dnf || st[ahead].dnf || pitted.has(behind) || pitted.has(ahead)) continue
        if (st[behind].cum < st[ahead].cum && rng() > race.overtaking) st[behind].cum = st[ahead].cum + 0.4
      }
      order = order.sort((a, b) => st[a].cum - st[b].cum)
    } else {
      // safety car bunches the field
      const lead = st[order[0]].cum
      order.forEach((c, i) => (st[c].cum = Math.min(st[c].cum, lead + i * 0.9)))
    }

    // overtakes on track (top 10, no pit involvement)
    order.slice(0, 10).forEach((c, i) => {
      const was = prevOrder.indexOf(c)
      if (was > i && !pitted.has(c) && !sc && l > 1) {
        const passed = prevOrder[i]
        if (passed && passed !== c && !pitted.has(passed) && !st[passed].dnf) events.push({ type: 'overtake', text: `${c} passes ${passed} for P${i + 1}`, code: c })
      }
    })
    if (order[0] !== prevLeader) events.push({ type: 'lead', text: `${order[0]} takes the lead`, code: order[0] })

    const dnfs = prevOrder.filter((c) => st[c].dnf)
    const fullOrder = [...order, ...dnfs]
    laps.push(snapshot(l, fullOrder, st, sc ? 'SC' : 'GREEN', rain, events, race, belief, Z, N, gridPos, pitted))
    prevOrder = fullOrder
    prevLeader = order[0]
  }


  // attributions: exact counterfactual decomposition of each driver's win probability change.
  // We swap the driver's inputs from last lap to this lap one group at a time; factors sum to the change.
  laps[0].attributions = {}
  for (let l = 1; l <= N; l++) {
    const cur = laps[l]
    const prev = laps[l - 1]
    const ref = cur.standings.find((r) => !r.dnf)?.code
    cur.attributions = {}
    cur.standings.forEach((row) => {
      const c = row.code
      const p0 = prev.probs[c].win
      if (row.dnf) {
        cur.attributions[c] = p0 > 0 ? [{ name: 'Retirement', value: -p0 }] : []
        return
      }
      const now = cur.comp[c]
      const was = prev.comp[c]
      // last lap's gap expressed against the same reference car
      const wasGap = prev.cum[c] - prev.cum[ref]
      const pitLoss = row.pitThisLap ? (cur.track === 'SC' ? 11 : 22) : 0
      const nowGap = cur.cum[c] - cur.cum[ref]
      const steps = []
      let b = wasGap + was.pace + was.stopsLeft * STOP_COST + was.tyre
      let pPrev = winProb(cur, c, b)
      steps.push({ name: cur.track === 'SC' && prev.track !== 'SC' ? 'Safety Car' : 'Rivals', value: pPrev - p0 })
      const swap = (name, db) => {
        b += db
        const p = winProb(cur, c, b)
        steps.push({ name, value: p - pPrev })
        pPrev = p
      }
      const wrongTyre = cur.rain ? !['INTER', 'WET'].includes(row.compound) : false
      swap(cur.rain ? (wrongTyre ? 'Slicks in rain' : 'Wet lap time') : 'Lap time', nowGap - pitLoss - wasGap + (now.pace - was.pace))
      if (pitLoss) swap('Pit loss', pitLoss)
      if (now.stopsLeft !== was.stopsLeft) swap('Stops left', (now.stopsLeft - was.stopsLeft) * STOP_COST)
      swap(row.pitThisLap ? 'Fresh tyres' : 'Tyre wear', now.tyre - was.tyre)
      cur.attributions[c] = steps.filter((x) => Math.abs(x.value) > 0.0005)
    })
  }

  return { race, grid, laps }
}

// S: Monte Carlo samples; STOP_COST: seconds lost per planned stop; TWO_STOP_GAIN: pace bonus per lap
const S = 400
const STOP_COST = 20
const TWO_STOP_GAIN = 0.36

// Race state after lap l: standings, gaps, tyres, weather, plus the model's probabilities for that lap
function snapshot(l, order, st, track, rain, events, race, belief, Z, N, gridPos, pitted = new Set()) {
  const alive = order.filter((c) => !st[c].dnf)
  const leadCum = alive.length ? st[alive[0]].cum : 0
  const standings = order.map((c, i) => ({
    code: c,
    pos: i + 1,
    gridPos: gridPos[c],
    gap: st[c].dnf ? null : +(st[c].cum - leadCum).toFixed(3),
    compound: st[c].compound,
    tyreAge: st[c].age,
    stops: st[c].stops,
    pitThisLap: pitted.has(c),
    dnf: st[c].dnf,
  }))
  const remaining = N - l
  const cum = {}
  const comp = {}
  alive.forEach((c) => {
    const s = st[c]
    cum[c] = s.cum
    comp[c] = {
      pace: remaining * ((1 - belief[c]) * 3.2 - (s.twoStop ? TWO_STOP_GAIN : 0)),
      stopsLeft: l === N ? 0 : s.plan.filter((p) => p > l).length,
      tyre: DEG[s.compound] * s.age * Math.min(remaining, 15) * 0.5,
    }
  })
  const snap = {
    lap: l,
    standings,
    track,
    rain,
    events,
    cum,
    comp,
    Z,
    sigma: 0.8 + 1.6 * Math.sqrt(remaining) + (track === 'SC' ? 3 : 0),
    weather: {
      rain,
      airTemp: race.airTemp + (rain ? -2 : 0),
      trackTemp: race.trackTemp + (rain ? -6 : 0) + Math.round(Math.sin(l / 9) * 2),
      humidity: rain ? 92 : 48,
    },
  }
  snap.base = Object.fromEntries(alive.map((c) => [c, cum[c] - leadCum + comp[c].pace + comp[c].stopsLeft * STOP_COST + comp[c].tyre]))
  snap.probs = predict(snap)
  return snap
}

const IDX = Object.fromEntries(DRIVERS.map((d, i) => [d.code, i]))

// Monte Carlo "model": stand in for the real lap by lap predictor
// Each sample adds noise to every projected time; win/podium = share of samples finishing 1st / top 3
function predict(snap) {
  const codes = Object.keys(snap.base)
  const win = {}, pod = {}, exp = {}
  codes.forEach((c) => ((win[c] = 0), (pod[c] = 0), (exp[c] = 0)))
  for (let k = 0; k < S; k++) {
    const sample = codes.map((c) => [c, snap.base[c] + snap.Z[k][IDX[c]] * snap.sigma]).sort((a, b) => a[1] - b[1])
    sample.forEach(([c], i) => {
      if (i === 0) win[c]++
      if (i < 3) pod[c]++
      exp[c] += i + 1
    })
  }
  const out = {}
  snap.standings.forEach((r) => {
    if (r.dnf) out[r.code] = { win: 0, podium: 0, expPos: null }
    else out[r.code] = { win: win[r.code] / S, podium: pod[r.code] / S, expPos: +(exp[r.code] / S).toFixed(1) }
  })
  return out
}

// win probability for driver c if their projected time were b (everyone else unchanged)
function winProb(snap, c, b) {
  let w = 0
  const others = Object.keys(snap.base).filter((x) => x !== c)
  for (let k = 0; k < S; k++) {
    const v = b + snap.Z[k][IDX[c]] * snap.sigma
    let ok = true
    for (const o of others) {
      if (snap.base[o] + snap.Z[k][IDX[o]] * snap.sigma < v) {
        ok = false
        break
      }
    }
    if (ok) w++
  }
  return w / S
}

// ---------- evaluation page mock numbers ----------
export const EVAL_METRICS = [
  { metric: 'Winner accuracy', ours: 0.63, grid: 0.5, note: 'Pre race, 2024 holdout' },
  { metric: 'Podium hit rate', ours: 0.71, grid: 0.6, note: 'Share of predicted podium finishers who finished top 3' },
  { metric: 'Rank correlation', ours: 0.78, grid: 0.69, note: 'Predicted vs final order' },
  { metric: 'Brier score (win)', ours: 0.041, grid: 0.052, note: 'Lower is better', lowerBetter: true },
  { metric: 'Log loss (win)', ours: 0.152, grid: 0.198, note: 'Lower is better', lowerBetter: true },
]

export const CALIBRATION = [
  [0.05, 0.04], [0.15, 0.13], [0.25, 0.27], [0.35, 0.31], [0.45, 0.48], [0.55, 0.52], [0.65, 0.69], [0.75, 0.71], [0.85, 0.88], [0.95, 0.93],
]

export const BRIER_BY_LAP = Array.from({ length: 11 }, (_, i) => ({
  pct: i * 10,
  ours: +(0.045 * Math.exp(-i / 4.5) + 0.004).toFixed(4),
  grid: +(0.052 * Math.exp(-i / 7) + 0.008).toFixed(4),
}))

export const TRUST_METRICS = [
  { name: 'Faithfulness', value: '92%', desc: 'Share of explanation claims that match the top SHAP factors for that lap' },
  { name: 'Factual accuracy', value: '97%', desc: 'Claims about race facts (pits, tyres, SC) verified against FastF1 data' },
  { name: 'Unsupported', value: '3%', desc: 'Statements with no support in attributions or race facts' },
  { name: 'Fan comprehension gain', value: '+24 pts', desc: 'Quiz score change, pre vs post using the tool (planned user study)' },
]
