import { api } from './api.js'

/**
 * Holds the part of a race that has already been revealed.
 *
 * The API serves car positions as int16 deltas for a time window rather than the whole race, so
 * this accumulates them as playback advances and never asks for anything past the playhead. It
 * also means the replay cannot show, and a curious viewer cannot read out of the page, where a
 * car ends up before the replay gets there.
 */
export class ProgressBuffer {
  constructor(raceId, manifest) {
    // null means the live session; `api.trackProgress` routes on it.
    this.raceId = raceId
    this.manifest = manifest
    this.cars = manifest.cars
    this.rate = manifest.sampleHz
    // The physical start line cuts through the grid. Cars behind it are encoded near the end of
    // the lap, and a pit-lane starter can be physically ahead of pole while still starting last.
    // Put every starter on one continuous race-progress axis before accumulating the deltas.
    this.starts = normalisedStarts(manifest)
    // distance travelled, in metres, per car per sample
    this.values = new Float32Array(manifest.samples * this.cars)
    this.loaded = 0 // samples filled
    this.pending = null
  }

  get loadedS() {
    return this.loaded / this.rate
  }

  /**
   * Make sure the race is fetched to `lookaheadS` past `throughS`.
   *
   * Fetches fixed blocks and keeps going until the lookahead is satisfied, rather than asking for
   * "a bit past wherever the playhead is". The latter is a feedback loop: each request only adds
   * as much race as the playhead just covered, so playback ends up limited by the request rate
   * instead of the playback speed - at 30x it settled at about 10x.
   */
  async ensure(throughS, lookaheadS = 300, chunkS = 300) {
    if (this.pending) return this.pending
    const target = Math.min(this.limit ?? this.manifest.samples,
      Math.ceil((throughS + lookaheadS) * this.rate))
    if (target <= this.loaded) return null
    this.pending = (async () => {
      try {
        while (this.loaded < target) {
          const wanted = Math.min(this.limit ?? this.manifest.samples,
            this.loaded + Math.ceil(chunkS * this.rate))
          const { firstSample, deltas } = await api.trackProgress(
            this.raceId, this.loaded / this.rate, wanted / this.rate,
          )
          if (!deltas.length) break
          this.#apply(firstSample, deltas)
        }
      } finally {
        this.pending = null
      }
    })()
    return this.pending
  }

  /** A live session's file grows; let the buffer follow it without being rebuilt. */
  extend(samples) {
    if (samples <= this.manifest.samples) return
    const grown = new Float32Array(samples * this.cars)
    grown.set(this.values.subarray(0, Math.min(this.values.length, grown.length)))
    this.values = grown
    this.manifest = { ...this.manifest, samples }
  }

  #apply(firstSample, deltas) {
    const { cars, values } = this
    const count = deltas.length / cars
    const starts = this.starts
    for (let i = 0; i < count; i += 1) {
      const sample = firstSample + i
      if (sample >= this.manifest.samples) break
      for (let car = 0; car < cars; car += 1) {
        const delta = deltas[i * cars + car] / 10 // decimetres -> metres
        // The very first sample of the race carries the car's absolute starting distance; every
        // later one is relative to the sample before it.
        const previous = sample === 0 ? starts[car] : values[(sample - 1) * cars + car]
        values[sample * cars + car] = sample === 0 ? previous : previous + delta
      }
    }
    this.loaded = Math.max(this.loaded, Math.min(firstSample + count, this.manifest.samples))
  }

  /** Distance travelled by each car at race time `t`, interpolated between samples. */
  at(t) {
    const exact = Math.max(0, Math.min(this.loaded - 1, t * this.rate))
    const i = Math.floor(exact)
    const f = exact - i
    const j = Math.min(this.loaded - 1, i + 1)
    const out = new Float32Array(this.cars)
    for (let car = 0; car < this.cars; car += 1) {
      const a = this.values[i * this.cars + car]
      const b = this.values[j * this.cars + car]
      out[car] = a + (b - a) * f
    }
    return out
  }
}

/**
 * Lap number from distance travelled.
 *
 * The manifest deliberately carries no table of lap times - that would state how far every car
 * got, which is the finishing order. The centre line is fitted, so it is a couple of per cent
 * shorter than the real circuit, but each physical lap still adds exactly one traversal of it to
 * a car's distance, so the count does not drift: measured against the real lap counts at Miami
 * and Interlagos it lands within half a lap over a full race.
 */
export function lapFor(distanceM, startM, lapLengthM) {
  return Math.max(1, Math.floor((distanceM - startM) / lapLengthM) + 1)
}

/**
 * Where every car is at race time `t`, with running order.
 *
 * Order is derived from distance travelled rather than taken from the model's snapshot, so it
 * stays correct between laps instead of jumping only when a lap completes. It reveals nothing
 * the positions already on screen do not.
 */
export function sampleField(manifest, buffer, t) {
  const distances = buffer.at(t)
  const field = manifest.drivers.map((driver, index) => ({
    index,
    driverNumber: driver.driverNumber,
    code: driver.code,
    team: driver.team,
    colour: driver.colour || '#888',
    distanceM: distances[index],
    lap: lapFor(distances[index], buffer.starts?.[index] ?? driver.startDm / 10, manifest.trackLengthM),
  }))
  const ranked = [...field].sort((a, b) => b.distanceM - a.distanceM)
  ranked.forEach((car, i) => { car.position = i + 1 })
  return { field, ranked }
}

/** Starting positions on a continuous progress axis, including pit-lane outliers. */
function normalisedStarts(manifest) {
  const lap = manifest.trackLengthM
  const starts = manifest.drivers.map((driver, index) => ({
    index,
    value: driver.startDm / 10 > lap / 2 ? driver.startDm / 10 - lap : driver.startDm / 10,
  }))
  const ordered = [...starts].sort((a, b) => b.value - a.value)
  if (ordered.length < 3) return starts.map((item) => item.value)

  const gaps = ordered.slice(0, -1).map((item, index) => item.value - ordered[index + 1].value)
  const ordinary = [...gaps].sort((a, b) => a - b).slice(0, Math.max(1, Math.ceil(gaps.length * 0.75)))
  const spacing = ordinary[Math.floor(ordinary.length / 2)] || 5
  // A large gap at the front is a pit-lane car whose physical coordinate is ahead of the grid,
  // not a car leading before lights out. Move every such outlier behind the regular grid while
  // preserving their relative order. Ordinary grid gaps are about five metres.
  const outlierGap = gaps.findIndex((gap) => gap > Math.max(30, spacing * 4))
  const split = outlierGap < 0 ? 0 : outlierGap + 1
  if (!split) return starts.map((item) => item.value)
  const regularMin = Math.min(...ordered.slice(split).map((item) => item.value))
  ordered.slice(0, split).forEach((item, offset) => { item.value = regularMin - spacing * (offset + 1) })
  const byIndex = new Map(ordered.map((item) => [item.index, item.value]))
  return starts.map((item) => byIndex.get(item.index))
}

/**
 * Race time at which one car completed each lap, read out of its own distance trace.
 *
 * The chart needs to place a lap on a time axis. The manifest deliberately carries no table of
 * lap times - that would state how far every car got, which is the finishing order - but the
 * positions already revealed contain the same information for the part of the race that has been
 * played, and nothing beyond it. A lap ends when distance travelled crosses a multiple of the
 * lap length; the crossing is interpolated between the two samples either side.
 *
 * Returns an array where index k holds the time lap k+1 was completed.
 */
export function lapCrossings(manifest, buffer, driverIndex) {
  const cars = manifest.cars
  const lapLength = manifest.trackLengthM
  // ProgressBuffer may have unwrapped a grid/pit-lane coordinate across the start line. Using
  // the raw manifest coordinate here while sampling the normalised trace moves every boundary
  // by almost a lap and can leave the UI stuck on its opening snapshot.
  const start = buffer.starts?.[driverIndex] ?? manifest.drivers[driverIndex].startDm / 10
  const out = []
  let lap = 0
  let previous = buffer.values[driverIndex] - start
  for (let i = 1; i < buffer.loaded; i += 1) {
    const value = buffer.values[i * cars + driverIndex] - start
    while (value >= (lap + 1) * lapLength) {
      const boundary = (lap + 1) * lapLength
      const span = value - previous
      const f = span > 0 ? (boundary - previous) / span : 0
      out.push((i - 1 + f) / buffer.rate)
      lap += 1
    }
    previous = value
  }
  return out
}

/**
 * Race time the replay clock moves to when lap `lap` is stepped to, or null if that lap's
 * completion has not been read out of the positions yet.
 *
 * Half-way into the following lap rather than on the line: at the instant the car crosses, every
 * car behind is still on the previous lap and the map would mark the whole field as lapped. The
 * counter is unaffected - it changes only at the next crossing. Never past what has been fetched.
 */
export function lapSeekTime(crossings, lap, loadedS) {
  const crossed = crossings[lap - 1]
  if (crossed == null) return null
  const next = crossings[lap]
  const into = next != null ? (next - crossed) / 2 : 40
  return Math.min(crossed + into, loadedS)
}

/**
 * Fetch positions forward until lap `lap` and the one after it have been read out of car
 * `driverIndex`'s trace, or the recording ends.
 *
 * Stepping laps while paused can move the target well past the lookahead the playhead keeps
 * fetched, and the crossing it needs does not exist until the positions through it do. Only ever
 * fetches up to the lap asked for plus one lap, as playing there would have. `stale()` is checked
 * after every await so a newer request supersedes this one. Resolves with the crossings found, or
 * null if superseded.
 */
export async function revealThroughLap(manifest, buffer, lap, { driverIndex = 0, chunkS = 300, stale = () => false } = {}) {
  let crossings = lapCrossings(manifest, buffer, driverIndex)
  const end = buffer.limit ?? buffer.manifest.samples
  while (crossings.length <= lap && buffer.loaded < end) {
    const before = buffer.loaded
    // How much to ask for in one request, from the median lap already revealed: a long skip is a
    // few requests rather than one per five minutes of race. Sizing only - the clock is placed
    // from the crossings themselves, and an underestimate just means one more pass.
    const durations = crossings.slice(1).map((t, i) => t - crossings[i]).sort((a, b) => a - b)
    const typical = durations.length ? durations[Math.floor(durations.length / 2)] : 0
    const wantS = Math.max(chunkS, (lap + 1 - crossings.length) * typical)
    await buffer.ensure(buffer.loadedS, wantS, wantS)
    if (stale()) return null
    if (buffer.loaded === before) break
    crossings = lapCrossings(manifest, buffer, driverIndex)
  }
  return crossings
}

/** Race time formatted as h:mm:ss. */
export function clock(seconds) {
  const total = Math.max(0, Math.round(seconds))
  const h = Math.floor(total / 3600)
  const m = Math.floor((total % 3600) / 60)
  const s = total % 60
  return h ? `${h}:${String(m).padStart(2, '0')}:${String(s).padStart(2, '0')}` : `${m}:${String(s).padStart(2, '0')}`
}
