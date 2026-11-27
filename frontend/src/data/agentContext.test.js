import { beforeEach, describe, expect, it } from 'vitest'
import { agentContext } from './agentContext.js'
import { setMlFamiliarity } from './mlFamiliarity.js'

// `agentContext` is the client half of the limit that makes this app's agent honest. The API's
// tool layer refuses anything past `lap` for a gated mode - but it refuses it *for the lap this
// object carries*. Send the wrong one and the server gates correctly against the wrong number,
// which is indistinguishable from not gating at all.

describe('agentContext', () => {
  beforeEach(() => {
    try { localStorage.clear() } catch { /* not available in every environment */ }
    setMlFamiliarity('new')
  })

  it('carries the lap the page is showing', () => {
    expect(agentContext({ snapshot: { lap: 12 }, activeModel: 'm', mode: 'replay' }).lap).toBe(12)
  })

  it('carries the mode, because the limits differ by mode', () => {
    // `analysis` is the one ungated mode - the race is over and openly being studied. Sending it
    // for a session in progress would lift the gate entirely.
    expect(agentContext({ snapshot: { lap: 3 }, mode: 'simulatedLive' }).mode).toBe('simulatedLive')
    expect(agentContext({ snapshot: { lap: 3 } }).mode).toBe('live')
  })

  it('defaults the mode to the gated one rather than to analysis', () => {
    // If a caller forgets to pass a mode, the safe failure is the restrictive one.
    expect(agentContext({ snapshot: { lap: 1 } }).mode).not.toBe('analysis')
  })

  it('passes the race id on, which is how the gate tells this race from the finished ones', () => {
    expect(agentContext({ snapshot: { lap: 5 }, mode: 'simulatedLive', raceId: '2026_19' }).raceId)
      .toBe('2026_19')
  })

  it('leaves the lap undefined before the first scored lap rather than inventing zero', () => {
    // Pre-start there is no lap. A literal 0 would read as "lap zero has been reached".
    expect(agentContext({ snapshot: null, mode: 'simulatedLive' }).lap).toBeUndefined()
  })

  it('reports the viewer machine-learning setting so the answer can be worded for them', () => {
    setMlFamiliarity('familiar')
    expect(agentContext({ snapshot: { lap: 1 } }).mlFamiliarity).toBe('familiar')
  })
})
