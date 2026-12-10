// Thin client for the FastAPI backend: pages call api.<endpoint>() instead of fetch().
// Base URL: VITE_API_BASE_URL if set at build time, else '/api' (same origin via nginx, Vite proxy or FastAPI).
const BASE_URL = (import.meta.env.VITE_API_BASE_URL || '/api').replace(/\/$/, '')

export class ApiError extends Error {
  constructor(message, status) {
    super(message)
    this.name = 'ApiError'
    this.status = status
  }
}

// One place for every HTTP call: JSON headers, optional abort signal, readable error messages
async function request(path, { signal, method = 'GET', body } = {}) {
  const headers = { Accept: 'application/json' }
  if (body !== undefined) headers['Content-Type'] = 'application/json'
  const response = await fetch(`${BASE_URL}${path}`, {
    signal, method, headers, body: body === undefined ? undefined : JSON.stringify(body),
  })
  if (!response.ok) {
    let message = `Request failed (${response.status})`
    try {
      const body = await response.json()
      // FastAPI validation errors are a list of {msg}; other errors are a string
      message = Array.isArray(body.detail) ? body.detail.map((item) => item.msg).join('; ') : body.detail || message
    } catch {
      // Preserve the HTTP fallback when the server did not return JSON.
    }
    throw new ApiError(message, response.status)
  }
  return response.json()
}

// One function per endpoint in src/api-service/main.py
export const api = {
  health: (options) => request('/health', options),
  races: (options) => request('/races', options),
  // Only the races one in-race model actually scored. The unfiltered list is the union across
  // models, which offers races a given model cannot replay.
  racesForModel: (modelId, options) =>
    request(`/races?task=inRace&model_id=${encodeURIComponent(modelId)}`, options),
  models: (task, options) => request(`/models?task=${encodeURIComponent(task)}`, options),
  prerace: (raceId, modelId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/prerace?model_id=${encodeURIComponent(modelId)}`, options),
  results: (raceId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/results?context=historical-analysis`, options),
  // How each pre-race forecast scored against the result (Brier, log loss, hits); outcome-revealing
  preraceScores: (raceId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/prerace/scores?context=historical-analysis`, options),
  lapManifest: (raceId, modelId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/laps?model_id=${encodeURIComponent(modelId)}`, options),
  lap: (raceId, lap, modelId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/laps/${lap}?model_id=${encodeURIComponent(modelId)}`, options),
  // Next-lap forecasts issued at the end of `lap` (race dynamics), plus last lap's forecasts with
  // what happened. Retrospective replay only; races without the capability answer 404.
  dynamics: (raceId, lap, options) =>
    request(`/races/${encodeURIComponent(raceId)}/laps/${lap}/dynamics`, options),
  history: (raceId, driverId, throughLap, modelId, options) =>
    request(
      `/races/${encodeURIComponent(raceId)}/drivers/${encodeURIComponent(driverId)}/probs` +
        `?through_lap=${throughLap}&model_id=${encodeURIComponent(modelId)}`,
      options,
    ),
  // Why one model has one driver where it has him, at one lap. Sentences only by default: the
  // evidence pack behind them is tens of kilobytes and the replay asks for this on every lap.
  raceExplanation: (raceId, lap, driverId, modelId, options) =>
    request(
      `/races/${encodeURIComponent(raceId)}/explanation?lap=${lap}` +
        `&driver_id=${encodeURIComponent(driverId)}&model_id=${encodeURIComponent(modelId)}`,
      options,
    ),
  liveStatus: (options) => request('/live/status', options),
  // The race session's key, not qualifying's: the pack is named for the race it is the order for.
  // Without one the API serves the newest pack it has, which is right while a weekend is running.
  qualifying: (sessionKey, options) =>
    request(sessionKey ? `/live/qualifying?session_key=${encodeURIComponent(sessionKey)}` : '/live/qualifying', options),
  liveSnapshot: (options) => request('/live/snapshot', options),
  liveHistory: (options) => request('/live/history', options),
  liveTrack: (options) => request('/live/track', options),
  // Just the growing sample count. The geometry beside it never changes, and refetching it on a
  // timer rebuilt the whole track layer every few seconds.
  liveTrackHead: (options) => request('/live/track/head', options),
  track: (raceId, options) => request(`/races/${encodeURIComponent(raceId)}/track`, options),
  // Positions come back as raw int16 deltas, and only for the stretch of race already revealed:
  // the whole file would say who wins before the replay starts.
  trackProgress: async (raceId, fromS, toS, { signal } = {}) => {
    // `raceId` of null means the live session, whose positions grow as the race runs.
    const path = raceId
      ? `/races/${encodeURIComponent(raceId)}/track/progress`
      : '/live/track/progress'
    const response = await fetch(
      `${BASE_URL}${path}?from_s=${fromS}&to_s=${toS}`,
      { signal, headers: { Accept: 'application/octet-stream' } },
    )
    if (!response.ok) throw new ApiError(`Could not load track positions (${response.status})`, response.status)
    return {
      firstSample: Number(response.headers.get('X-First-Sample') || 0),
      deltas: new Int16Array(await response.arrayBuffer()),
    }
  },
  trackEvents: (raceId, toS, options) =>
    request(`/races/${encodeURIComponent(raceId)}/track/events?to_s=${toS}`, options),
  agentStatus: (options) => request('/agent/status', options),
  agentQuery: (payload, options) => request('/agent/query', { ...options, method: 'POST', body: payload }),
  evaluation: (task, modelId, split = 'test', options) =>
    request(
      `/evaluation?task=${encodeURIComponent(task)}&model_id=${encodeURIComponent(modelId)}&split=${encodeURIComponent(split)}`,
      options,
    ),
}
