/**
 * What changed between two snapshots, in the words a commentator could defend.
 *
 * This is deliberately deterministic and LLM-free. It is the layer that still works when the
 * language model is unreachable, and it is also the evidence a model is given rather than being
 * asked to spot changes for itself - a model asked "what happened" will find something whether
 * or not anything did.
 *
 * Three rules shape almost all of it:
 *
 *   A position change is not automatically an overtake. Most of them are pit stops resolving,
 *   and calling a stop an overtake is the single most common way a timing feed is misread.
 *
 *   A car that vanishes from the tower has not necessarily retired. The tower is built from laps
 *   completed, so a missing car may be a lap behind, a dropped message, or genuinely in the
 *   garage. We report that it stopped appearing, which is what we actually know.
 *
 *   One cause, one line. A stop that drops a car three places does not deserve three sentences,
 *   so the cars that gained from it are folded into the stop that caused it.
 */

// A probability move worth remarking on. Below this the models jitter lap to lap and a feed that
// narrates every wobble teaches the viewer to ignore it.
const PROB_MOVE = 0.08
// Most lines to emit for one lap, highest priority first. A feed nobody can read is not a feed.
const MAX_PER_LAP = 4

const PRIORITY = { retirement: 0, safetyCar: 1, pit: 2, overtake: 3, probability: 4, leader: 5 }

const byId = (snapshot) => new Map((snapshot?.drivers || []).map((d) => [d.driverId, d]))

const pct = (value) => `${Math.round((value ?? 0) * 100)}%`

/**
 * Events between two snapshots, most important first and already deduplicated.
 *
 * `previous` may be null, in which case nothing is returned: the first snapshot of a session has
 * no change to describe, and inventing a baseline to compare it against would manufacture events.
 */
export function detectEvents(previous, current) {
  if (!previous || !current) return []
  if (previous.sessionKey !== current.sessionKey) return []
  const before = byId(previous)
  const after = byId(current)
  const events = []

  // Who stopped. Found first, because a stop explains the position changes around it and those
  // must not then be reported again as overtakes.
  const pitted = new Set()
  for (const driver of current.drivers || []) {
    const was = before.get(driver.driverId)
    if (!was) continue
    if ((driver.stops ?? 0) > (was.stops ?? 0)) {
      pitted.add(driver.driverId)
      const lost = (driver.position ?? 0) - (was.position ?? 0)
      events.push({
        kind: 'pit',
        driverId: driver.driverId,
        code: driver.code,
        lap: current.lap,
        text: lost > 0
          ? `${driver.code} pitted and came out P${driver.position}, losing ${lost} place${lost === 1 ? '' : 's'}`
          : `${driver.code} pitted and held P${driver.position}`,
        detail: { compound: driver.compound, stops: driver.stops },
      })
    }
  }

  // Cars that gained places only because somebody ahead stopped have not overtaken anyone.
  for (const driver of current.drivers || []) {
    const was = before.get(driver.driverId)
    if (!was || pitted.has(driver.driverId)) continue
    const gained = (was.position ?? 0) - (driver.position ?? 0)
    if (gained <= 0) continue
    // Who they are now ahead of that they were behind before, excluding anyone in the pits.
    const passed = (current.drivers || []).filter((other) => {
      const otherWas = before.get(other.driverId)
      return otherWas && !pitted.has(other.driverId)
        && (otherWas.position ?? 0) < (was.position ?? 0)
        && (other.position ?? 0) > (driver.position ?? 0)
    })
    if (!passed.length) continue
    events.push({
      kind: 'overtake',
      driverId: driver.driverId,
      code: driver.code,
      lap: current.lap,
      text: `${driver.code} is up to P${driver.position}, ahead of ${passed.map((p) => p.code).join(' and ')}`,
      detail: { from: was.position, to: driver.position },
    })
  }

  // Cars that stopped appearing. Reported as exactly that, never as a retirement.
  for (const [id, was] of before) {
    if (after.has(id)) continue
    events.push({
      kind: 'retirement',
      driverId: id,
      code: was.code,
      lap: current.lap,
      text: `${was.code} has stopped appearing in the timing tower, last seen P${was.position} on lap ${was.lap}`,
      caveat: 'this may be a retirement or simply missing timing data; it is not confirmed either way',
    })
  }

  // What the models did, which is the part of the feed this project exists for.
  for (const driver of current.drivers || []) {
    const was = before.get(driver.driverId)
    if (!was) continue
    const move = (driver.winProbability ?? 0) - (was.winProbability ?? 0)
    if (Math.abs(move) < PROB_MOVE) continue
    const points = Math.round(Math.abs(move) * 100)
    events.push({
      kind: 'probability',
      driverId: driver.driverId,
      code: driver.code,
      lap: current.lap,
      text: `the model moved ${driver.code} from ${pct(was.winProbability)} to ${pct(driver.winProbability)}, `
        + `${move > 0 ? 'up' : 'down'} ${points} percentage point${points === 1 ? '' : 's'}`,
      detail: { from: was.winProbability, to: driver.winProbability },
    })
  }

  // A change of leader is always worth a line.
  const leaderNow = (current.drivers || [])[0]
  const leaderBefore = (previous.drivers || [])[0]
  if (leaderNow && leaderBefore && leaderNow.driverId !== leaderBefore.driverId) {
    events.push({
      kind: 'leader',
      driverId: leaderNow.driverId,
      code: leaderNow.code,
      lap: current.lap,
      text: `${leaderNow.code} leads, ahead of ${leaderBefore.code}`,
    })
  }

  // One line per driver per lap: the highest-priority thing that happened to them. A car that
  // pitted, lost two places and whose probability fell is one story, not three.
  const best = new Map()
  for (const event of events) {
    const held = best.get(event.driverId)
    if (!held || PRIORITY[event.kind] < PRIORITY[held.kind]) best.set(event.driverId, event)
  }
  return [...best.values()]
    .sort((a, b) => PRIORITY[a.kind] - PRIORITY[b.kind])
    .slice(0, MAX_PER_LAP)
    .map((event) => ({ ...event, id: `${current.sessionKey}:${current.lap}:${event.driverId}:${event.kind}` }))
}

/**
 * One English sentence for a lap, built from the events alone.
 *
 * This is the commentary when no language model is available, and the fallback when one times out
 * or contradicts the evidence. It says less than a model would and nothing that is not in front
 * of it, which on balance is the better failure.
 */
export function summarise(events, snapshot) {
  if (!snapshot) return ''
  if (!events.length) return `Lap ${snapshot.lap}: no change worth reporting.`
  return `Lap ${snapshot.lap}: ${events.map((e) => e.text).join('; ')}.`
}
