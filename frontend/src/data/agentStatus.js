import { useEffect, useState } from 'react'
import { api } from './api.js'

// One request per page load, shared by everything that wants to know: the answer only changes when
// the server is redeployed with or without a key.
let pending = null
const ask = () => {
  if (!pending) pending = api.agentStatus().then((s) => Boolean(s?.configured)).catch(() => false)
  return pending
}

/**
 * Whether the Race Agent can answer at all: null while unknown, then true or false.
 *
 * Callers that would ask the agent on their own - the commentary feed embellishing a lap - check
 * this first. A server without a key answers every such request with a 503; asking anyway fills
 * the logs with errors for a feature nobody turned on.
 */
export function useAgentConfigured() {
  const [configured, setConfigured] = useState(null)
  useEffect(() => {
    let live = true
    ask().then((value) => { if (live) setConfigured(value) })
    return () => { live = false }
  }, [])
  return configured
}
