import { api } from './api.js'

/**
 * The races Race Replay can play: those scored by every installed release model.
 *
 * The app-wide race list is the union across every model, so it offers races the release
 * candidates were never backtested over. Anything that links into the replay has to use this
 * list, or the replay page would quietly move the viewer to a different race on arrival.
 *
 * Resolves to { models: [release model ids], races: [catalog rows, in the first model's order] }.
 */
export async function playableRaces({ signal } = {}) {
  const models = await api.models('inRace', { signal })
  const ids = models.filter((m) => m.release && m.available).map((m) => m.id)
  if (!ids.length) return { models: [], races: [] }
  const lists = await Promise.all(ids.map((id) => api.racesForModel(id, { signal })))
  const shared = lists.reduce(
    (keep, items) => new Set([...keep].filter((raceId) => items.some((item) => item.raceId === raceId))),
    new Set(lists[0]?.map((item) => item.raceId) || []),
  )
  return { models: ids, races: (lists[0] || []).filter((item) => shared.has(item.raceId)) }
}
