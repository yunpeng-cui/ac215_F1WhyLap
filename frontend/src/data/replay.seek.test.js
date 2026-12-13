import { beforeEach, describe, expect, it, vi } from 'vitest'

// Regression for "Next lap while paused leaves the cars behind": stepping laps faster than the
// playhead's lookahead fetch moved the lap counter but not the race clock, because the lap's
// completion time had not been read out of positions that were never fetched. Play then resumed
// from the old time.

// One synthetic car at a steady 10 m/s on a 1000 m lap, sampled at 1 Hz: lap k is completed at
// exactly 100k seconds, and the race (10 laps) ends at 1000 s.
const RATE = 1
const SAMPLES = 1001
const manifest = {
  cars: 1,
  sampleHz: RATE,
  samples: SAMPLES,
  trackLengthM: 1000,
  drivers: [{ driverNumber: 1, code: 'AAA', startDm: 0 }],
}

const calls = []
vi.mock('./api.js', () => ({
  api: {
    trackProgress: vi.fn(async (raceId, fromS, toS) => {
      calls.push([fromS, toS])
      const first = Math.floor(fromS * RATE)
      const last = Math.min(SAMPLES, Math.floor(toS * RATE) + 1)
      // 10 m per sample, in decimetres; the first sample of the race carries the start instead.
      const deltas = new Int16Array(Math.max(0, last - first)).fill(100)
      return { firstSample: first, deltas }
    }),
  },
}))

const { ProgressBuffer, lapCrossings, lapSeekTime, revealThroughLap } = await import('./replay.js')

const freshBuffer = async (throughS) => {
  const buffer = new ProgressBuffer('test', manifest)
  await buffer.ensure(throughS, 0, 300)
  return buffer
}

beforeEach(() => { calls.length = 0 })

describe('seeking the replay clock to a stepped lap', () => {
  it('cannot place a lap that lies past the fetched positions (the bug)', async () => {
    const buffer = await freshBuffer(300)
    // What the old step() did: look the lap up in the crossings already buffered. Lap 7 is not
    // there, so the clock silently stayed where it was while the counter moved on.
    expect(lapSeekTime(lapCrossings(manifest, buffer, 0), 7, buffer.loadedS)).toBeNull()
  })

  it('fetches forward to the stepped lap and lands half-way into the next one', async () => {
    const buffer = await freshBuffer(300)
    const crossings = await revealThroughLap(manifest, buffer, 7, { chunkS: 100 })
    expect(crossings[6]).toBeCloseTo(700)
    expect(lapSeekTime(crossings, 7, buffer.loadedS)).toBeCloseTo(750)
    // Real race timing, not lap x average: a slow lap would move this, a constant would not.
    // And no further than the lap after the target - nothing later in the race is revealed.
    expect(buffer.loadedS).toBeLessThanOrEqual(900 + 100)
  })

  it('reaches a distant lap in one pass without waiting on every lap between', async () => {
    const buffer = await freshBuffer(300)
    await revealThroughLap(manifest, buffer, 9, { chunkS: 600 })
    expect(lapSeekTime(lapCrossings(manifest, buffer, 0), 9, buffer.loadedS)).toBeCloseTo(950)
    expect(calls.length).toBeLessThanOrEqual(3)
  })

  it('lets the newest step win: a superseded request resolves to nothing', async () => {
    const buffer = await freshBuffer(100)
    let token = 1
    const older = revealThroughLap(manifest, buffer, 4, { chunkS: 100, stale: () => token !== 1 })
    token = 2
    const newer = revealThroughLap(manifest, buffer, 8, { chunkS: 100, stale: () => token !== 2 })
    expect(await older).toBeNull()
    const crossings = await newer
    expect(lapSeekTime(crossings, 8, buffer.loadedS)).toBeCloseTo(850)
  })

  it('stops at the end of the recording rather than looping, and sits 40 s past the last line', async () => {
    const buffer = await freshBuffer(300)
    const crossings = await revealThroughLap(manifest, buffer, 10, { chunkS: 600 })
    expect(buffer.loaded).toBe(SAMPLES)
    expect(crossings).toHaveLength(10)
    // No lap 11 to be half-way into, and never past the last sample.
    expect(lapSeekTime(crossings, 10, buffer.loadedS)).toBeCloseTo(1001)
  })
})
