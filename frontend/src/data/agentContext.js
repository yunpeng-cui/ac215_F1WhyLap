import { mlFamiliarity } from './mlFamiliarity.js'

/**
 * What the agent is told about where the viewer is, for every request from this app.
 *
 * One builder rather than one per caller, because the commentary and the chat must agree: if the
 * feed is gated at lap 12 and the chat is not, a viewer can simply ask the chat what the feed
 * will not say. The limits themselves live in the API's tool layer - this only tells it which
 * race, which lap and which mode to apply them to.
 */
export function agentContext({ snapshot, activeModel, mode = 'live', raceId }) {
  return {
    lap: snapshot?.lap,
    inRaceModelId: activeModel,
    mode,
    // Only the simulated mode has a race id; a live session has none, and the gate needs it to
    // tell this race from the earlier ones whose results are legitimately open.
    raceId,
    // Settings -> Machine learning: plain words for viewers new to it
    mlFamiliarity: mlFamiliarity(),
  }
}
