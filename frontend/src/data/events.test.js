import { describe, expect, it } from 'vitest'
import { detectEvents, summarise } from './events.js'

// The deterministic commentary layer: what the page says when the language model is slow, down,
// or has written something that failed its check. It is the floor the feed never drops below, so
// the thing worth testing is that it never reports something that did not happen.

const car = (driverId, code, position, extra = {}) => ({
  driverId, code, position, stops: 0, winProbability: 0.1, ...extra,
})

const snapshot = (lap, drivers, sessionKey = 'race-1') => ({ sessionKey, lap, drivers })

describe('detectEvents', () => {
  it('reports nothing for the first snapshot of a session', () => {
    // There is no change to describe yet. Inventing a baseline would manufacture events on lap
    // one of every race.
    expect(detectEvents(null, snapshot(1, [car('ver', 'VER', 1)]))).toEqual([])
  })

  it('reports nothing across two different sessions', () => {
    // Switching race mid-feed must not produce "overtakes" out of two unrelated fields.
    const before = snapshot(30, [car('ver', 'VER', 1)], 'race-1')
    const after = snapshot(2, [car('ver', 'VER', 5)], 'race-2')
    expect(detectEvents(before, after)).toEqual([])
  })

  it('notices a pit stop from the stop counter rising', () => {
    const before = snapshot(20, [car('ver', 'VER', 1, { stops: 0 })])
    const after = snapshot(21, [car('ver', 'VER', 4, { stops: 1 })])
    const kinds = detectEvents(before, after).map((e) => e.kind)
    expect(kinds).toContain('pit')
  })

  it('does not also call the places lost to a pit stop an overtake', () => {
    // The stop explains the position change. Reporting both would tell a viewer the car was
    // passed by three rivals when it drove into the pit lane.
    const before = snapshot(20, [car('ver', 'VER', 1, { stops: 0 }), car('nor', 'NOR', 2)])
    const after = snapshot(21, [car('ver', 'VER', 2, { stops: 1 }), car('nor', 'NOR', 1)])
    const forVer = detectEvents(before, after).filter((e) => e.driverId === 'ver')
    expect(forVer.map((e) => e.kind)).toEqual(['pit'])
  })

  it('describes a car only once per lap', () => {
    const before = snapshot(20, [car('ver', 'VER', 1, { stops: 0, winProbability: 0.8 })])
    const after = snapshot(21, [car('ver', 'VER', 6, { stops: 1, winProbability: 0.1 })])
    const ids = detectEvents(before, after).map((e) => e.driverId)
    expect(new Set(ids).size).toBe(ids.length)
  })
})

describe('summarise', () => {
  it('says the lap had nothing in it rather than going silent', () => {
    // An empty line leaves the previous lap's text on screen, which reads as if the race stopped.
    expect(summarise([], snapshot(14, []))).toBe('Lap 14: no change worth reporting.')
  })

  it('uses only the text the detector produced', () => {
    const line = summarise([{ text: 'VER pits from P1' }], snapshot(21, []))
    expect(line).toBe('Lap 21: VER pits from P1.')
  })

  it('returns an empty string with no snapshot instead of naming an undefined lap', () => {
    expect(summarise([{ text: 'something' }], null)).toBe('')
  })
})
