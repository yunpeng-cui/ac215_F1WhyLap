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
  models: (task, options) => request(`/models?task=${encodeURIComponent(task)}`, options),
  prerace: (raceId, modelId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/prerace?model_id=${encodeURIComponent(modelId)}`, options),
  results: (raceId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/results?context=historical-analysis`, options),
  lapManifest: (raceId, modelId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/laps?model_id=${encodeURIComponent(modelId)}`, options),
  lap: (raceId, lap, modelId, options) =>
    request(`/races/${encodeURIComponent(raceId)}/laps/${lap}?model_id=${encodeURIComponent(modelId)}`, options),
  history: (raceId, driverId, throughLap, modelId, options) =>
    request(
      `/races/${encodeURIComponent(raceId)}/drivers/${encodeURIComponent(driverId)}/probs` +
        `?through_lap=${throughLap}&model_id=${encodeURIComponent(modelId)}`,
      options,
    ),
  agentStatus: (options) => request('/agent/status', options),
  agentQuery: (payload, options) => request('/agent/query', { ...options, method: 'POST', body: payload }),
  evaluation: (task, modelId, split = 'test', options) =>
    request(
      `/evaluation?task=${encodeURIComponent(task)}&model_id=${encodeURIComponent(modelId)}&split=${encodeURIComponent(split)}`,
      options,
    ),
}
