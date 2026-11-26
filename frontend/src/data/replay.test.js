import { describe, expect, it } from 'vitest'
import { clock, lapFor } from './replay.js'

// The replay's arithmetic. Not the animation - that needs a browser and proves little - but the
// two functions whose answers end up as text on screen and as the lap the agent is gated on.

describe('clock', () => {
  it('drops the hour until there is one', () => {
    // A race that has run nine minutes should not read 0:09:12; it is the clock a viewer glances
    // at while the cars are moving.
    expect(clock(552)).toBe('9:12')
  })

  it('pads minutes and seconds once an hour is shown', () => {
    expect(clock(3723)).toBe('1:02:03')
  })

  it('shows zero rather than a negative time before the start', () => {
    // `nowRef` can sit fractionally below zero while the playhead is being seeded.
    expect(clock(-5)).toBe('0:00')
  })

  it('rounds to the nearest second instead of truncating', () => {
    expect(clock(89.6)).toBe('1:30')
  })
})

describe('lapFor', () => {
  const START = 100
  const LAP = 4000

  it('counts the first lap as lap 1, not lap 0', () => {
    // An off-by-one here shifts every lap label and, with it, the lap the agent is told about.
    expect(lapFor(START, START, LAP)).toBe(1)
  })

  it('ticks over exactly on the line', () => {
    expect(lapFor(START + LAP - 1, START, LAP)).toBe(1)
    expect(lapFor(START + LAP, START, LAP)).toBe(2)
  })

  it('never returns less than one for a car behind the start line', () => {
    // The centre line is a fitted loop, so a car can measure slightly before its own start.
    // Lap 0 would be rendered as a blank, and a negative lap would index out of the field.
    expect(lapFor(START - 50, START, LAP)).toBe(1)
  })

  it('keeps counting across many laps without drifting', () => {
    expect(lapFor(START + LAP * 56, START, LAP)).toBe(57)
  })
})
