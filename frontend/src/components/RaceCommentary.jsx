import { useEffect, useRef, useState } from 'react'
import { api } from '../data/api.js'
import { useAgentConfigured } from '../data/agentStatus.js'
import { agentContext } from '../data/agentContext.js'
import { detectEvents, outlookLine } from '../data/events.js'
import { scrollToEnd } from '../data/scroll.js'
import { useAdvanced } from '../data/mlFamiliarity.js'
import Markdown from './Markdown.jsx'

// How long the language model gets before the lap's deterministic line stands as final.
//
// Measured, not guessed: a real question against the live session took 56 seconds end to end on
// this machine. The first version allowed 12, so every enrichment timed out and the feed quietly
// stayed deterministic - working exactly as designed, and never once showing what the design was
// for. The measured line still appears instantly; this is only how long the better version has
// to arrive and replace it.
const ENRICH_TIMEOUT_MS = 60_000
// Lines kept on screen. Older ones scroll away rather than growing the page without limit.
const FEED_LIMIT = 40
// Bump when the commentary prompt or the event vocabulary changes. It is part of the cache key,
// so old wording cannot survive a change to the thing that produced it - the failure this
// project has now hit three times in other guises.
const COMMENTARY_VERSION = 3 // 2: briefed with SHAP; 3: one short line, the lap's biggest change only
const CACHE_PREFIX = 'whylap.commentary.v1'
// How long the agent waits for the lap's SHAP explanation before writing without it. The
// explanation is a separate request and usually lands well inside this.
const QUESTION_LIMIT = 1000 // AgentQuery.question max_length in src/api-service/main.py
const WHY_WAIT_MS = 4_000
// A commentary line is one glance long. An agent answer longer than this is an explanation, not
// commentary, and the measured line stands instead.
const LINE_LIMIT = 200
// Cached lines to keep. A session is an hour of laps; this is generous and bounded.
const CACHE_LIMIT = 300

/**
 * One cache entry per lap of one session under one model.
 *
 * Keyed on the model as well as the lap, because the line describes what *that* model did. Keying
 * on `(session, lap)` alone would leave yesterday's wording beside today's model and look
 * entirely healthy - the same shape as a stored sentence drifting from the arithmetic it
 * describes, or a verification count copied out of the file it was computed from.
 */
function cacheKey({ sessionKey, lap, model }) {
  return `${CACHE_PREFIX}:${sessionKey}:${lap}:${model || 'none'}:${COMMENTARY_VERSION}`
}

function readCache(key) {
  try {
    return localStorage.getItem(key) || ''
  } catch {
    return '' // private window, blocked storage: the feed works without it
  }
}

function writeCache(key, text) {
  try {
    localStorage.setItem(key, text)
    // Keep the store bounded. Only this app's commentary keys are considered.
    const keys = Object.keys(localStorage).filter((k) => k.startsWith(CACHE_PREFIX))
    if (keys.length > CACHE_LIMIT) keys.sort().slice(0, keys.length - CACHE_LIMIT).forEach((k) => localStorage.removeItem(k))
  } catch {
    // Nothing to do: the line is already on screen.
  }
}

/**
 * Automatic commentary on a session, as a feed beside the race.
 *
 * Two layers, and the order matters. The deterministic layer reads the difference between two
 * snapshots and writes a sentence from what it finds; it is always what appears first, so the
 * feed never waits on a network call and never goes silent when the language model is down. The
 * model is then given those same events and asked to say it better - and its line replaces the
 * plain one only if every driver and lap it mentions is actually in the snapshot.
 *
 * A lap already written about is read from the cache instead of being asked for again. Laps do
 * not change after the fact, so a second call could only cost money and produce different words
 * for the same facts.
 */
export default function RaceCommentary({
  snapshot, activeModel, enabled = true, mode = 'live', raceId, why, layout = 'feed',
}) {
  const [feed, setFeed] = useState([])
  const [enrich, setEnrich] = useState(true)
  // Only embellish with the agent when the server has one: unknown (null) and absent both mean no.
  const agentReady = useAgentConfigured() === true
  const [advanced] = useAdvanced()
  const previous = useRef(null)
  const lastLap = useRef(null)
  const endRef = useRef(null)
  // Paged layout only: which line is on screen, counted back from the END of the feed. Counting
  // backwards is what makes "follow the newest" the do-nothing case - the feed grows at the end,
  // so a forward index would need bumping every lap to stay put, and a lap arriving while the
  // reader was looking back would drag them forward off the line they were reading.
  const [back, setBack] = useState(0)
  // An eventful lap waiting for its SHAP explanation before the agent is asked to write it up
  const pending = useRef(null)

  /**
   * Ask the agent for two sentences on a lap, briefed with the measured events and, when it has
   * arrived, the model's SHAP explanation for the favourite. The explanation is the only source of
   * "why"; the measured events are the only source of "what happened".
   */
  const writeUp = (job, reasons) => {
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), ENRICH_TIMEOUT_MS)
    const top = mostImportant(job.events)
    const brief = top ? `- ${headline(top)}${top.caveat ? ` (${top.caveat})` : ''}` : ''
    const ask = (lines) => {
      const shap = lines.length
        ? `\nWhy the favourite's win chance moved (lap ${reasons.lap}):\n${lines.map((line) => `- ${line}`).join('\n')}\n`
        : ''
      return `You are a live race commentator. The biggest change on lap ${job.lap}:\n${brief}\n${shap}`
        + 'Write ONE short sentence (at most 20 words) for a TV viewer: say that change and, if it fits '
        + 'in a few words, its effect on the win chance. Do not explain further, do not list factors, do '
        + 'not say "the model". No driver, lap or fact that is not above. Do not call any tools.'
    }
    // The API takes at most QUESTION_LIMIT characters and answers 422 above it; five SHAP sentences
    // on a busy lap went over. Drop explanation lines from the end (the first ones carry the change
    // and its factors) rather than send a briefing that is refused outright.
    let lines = (reasons?.lines || []).slice(0, 2)
    let question = ask(lines)
    while (question.length > QUESTION_LIMIT && lines.length) {
      lines = lines.slice(0, -1)
      question = ask(lines)
    }
    // Deliberately NOT aborted by an effect's cleanup. The snapshot is refetched every ten
    // seconds and each poll hands back a new object, so a cleanup that cancels would kill the
    // request roughly five times before it could answer - which is exactly what happened: every
    // call came back ERR_ABORTED and the feed stayed deterministic while looking healthy.
    api.agentQuery({
      question: question.slice(0, QUESTION_LIMIT),
      context: agentContext({ snapshot: job.snapshot, activeModel, mode, raceId }),
      history: [],
    }, { signal: controller.signal })
      .then((result) => {
        clearTimeout(timer)
        const text = (result?.answer || '').trim()
        if (text.length > LINE_LIMIT || !trustworthy(text, job.snapshot)) return
        writeCache(job.key, text)
        setFeed((current) => current.map((row) => (row.id === job.id ? { ...row, text, source: 'agent' } : row)))
      })
      .catch(() => { /* the measured line is already on screen and stands */ })
  }

  // Do not carry a previous race's words or comparison snapshot into a new session.
  useEffect(() => {
    setFeed([])
    setBack(0)
    previous.current = null
    lastLap.current = null
  }, [snapshot?.sessionKey])

  useEffect(() => {
    if (!enabled || !snapshot) return undefined
    if (lastLap.current === snapshot.lap) return undefined
    const before = previous.current
    previous.current = snapshot
    lastLap.current = snapshot.lap
    if (!before) {
      // Change detection cannot produce an event without a previous lap, but an empty feed looks
      // broken. Describe only the first snapshot already on screen; no future result or inferred
      // cause is introduced.
      const leader = (snapshot.drivers || []).slice()
        .sort((a, b) => (a.position ?? 99) - (b.position ?? 99))[0]
      const text = leader
        ? `${leader.code} leads, ${Math.round((leader.winProbability ?? 0) * 100)}% to win.`
        : 'First timing snapshot in.'
      setFeed([{
        id: `${snapshot.sessionKey}:${snapshot.lap}:opening`,
        lap: snapshot.lap,
        text,
        events: [],
        source: 'measured',
      }])
      return undefined
    }

    const events = detectEvents(before, snapshot)
    const id = `${snapshot.sessionKey}:${snapshot.lap}`
    const key = cacheKey({ sessionKey: snapshot.sessionKey, lap: snapshot.lap, model: activeModel })
    const cached = readCache(key)
    // A live feed should advance every completed lap. Eventful laps get the measured delta;
    // quiet laps get a compact state line instead of leaving L1 on screen for half a race.
    // One line, the lap's biggest change only: a feed that explains is a feed nobody reads.
    // A quiet lap gets the most confident next-lap outlook if there is one (forecast, labelled so),
    // otherwise the state line. Eventful laps are never displaced by a forecast.
    const plain = events.length ? `${headline(mostImportant(events))}.` : (outlookLine(snapshot) || steadySummary(snapshot))
    setFeed((current) => [
      ...current,
      { id, lap: snapshot.lap, text: cached || plain, events: events.length ? [mostImportant(events)] : [], source: cached ? 'cached' : 'measured' },
    ].slice(-FEED_LIMIT))

    // Do not spend an LLM call inventing colour for a lap with no measured event. The state line
    // is already the complete, grounded account of that lap.
    if (!events.length || !enrich || !agentReady || cached) return undefined
    const job = { id, key, lap: snapshot.lap, events, snapshot }
    if (why?.lap === snapshot.lap && why.lines?.length) {
      writeUp(job, why)
      return undefined
    }
    // The explanation for this lap is still on its way; give it a moment, then write without it.
    pending.current = job
    const timer = setTimeout(() => {
      if (pending.current?.id !== job.id) return
      pending.current = null
      writeUp(job, null)
    }, WHY_WAIT_MS)
    return () => clearTimeout(timer)
    // Keyed on the lap, not on the snapshot object: the object is new on every poll, the lap is
    // what actually changed.
  }, [snapshot?.sessionKey, snapshot?.lap, enabled, enrich, agentReady, activeModel])  // eslint-disable-line react-hooks/exhaustive-deps

  // The lap's SHAP explanation arrived: release a write-up that was waiting for it. It is not
  // printed under the line - the Why panel is where the explanation lives.
  useEffect(() => {
    if (!why?.lines?.length) return
    if (pending.current?.lap === why.lap) {
      const job = pending.current
      pending.current = null
      writeUp(job, why)
    }
  }, [why?.lap, why?.driver, why?.lines?.length])  // eslint-disable-line react-hooks/exhaustive-deps

  // Only the scrolling feed chases its own tail. The paged layout shows one line, and scrolling
  // it into view would fight the pager every time a lap landed. It is the feed's own box that
  // scrolls, never the page: `scrollIntoView` here pulled the whole live page back up to the
  // commentary on every new line, away from whatever the viewer had scrolled down to.
  useEffect(() => {
    if (layout === 'feed') scrollToEnd(endRef.current)
  }, [feed, layout])

  if (layout === 'paged') {
    // Clamped here rather than in an effect. The feed is trimmed to FEED_LIMIT, so a reader
    // parked far back can have the line under them dropped; recomputing on read lands them on
    // the oldest line that still exists instead of on an undefined row.
    const depth = Math.min(back, Math.max(0, feed.length - 1))
    const row = feed[feed.length - 1 - depth]
    return (
      <div className="commentary paged">
        <div className="track-head">
          <b>Commentary</b>
          <span className="pager">
            <button className="btn tiny" onClick={() => setBack((n) => n + 1)}
              disabled={depth >= feed.length - 1} aria-label="Earlier lap">‹</button>
            <span className="small muted mono">
              {feed.length ? `${feed.length - depth} / ${feed.length}` : '—'}
            </span>
            <button className="btn tiny" onClick={() => setBack((n) => Math.max(0, n - 1))}
              disabled={depth === 0} aria-label="Later lap">›</button>
          </span>
        </div>
        {row ? (
          <article className={`feed-row${row.source === 'measured' ? '' : ' from-agent'}`}>
            <span className="feed-lap">L{row.lap}</span>
            <Markdown text={row.text} />
            {row.events.some((e) => e.caveat) && (
              <p className="small muted">{row.events.filter((e) => e.caveat).map((e) => e.caveat).join('; ')}.</p>
            )}
          </article>
        ) : (
          <p className="small muted">Starts after the first lap.</p>
        )}
        {depth > 0 && (
          <button className="btn tiny latest" onClick={() => setBack(0)}>Latest</button>
        )}
      </div>
    )
  }

  return (
    <div className="commentary">
      <div className="track-head">
        <b>Commentary</b>
        {advanced && (
          <label className="small muted enrich-toggle">
            <input type="checkbox" checked={enrich} onChange={(e) => setEnrich(e.target.checked)} />
            {' '}agent writes it
          </label>
        )}
      </div>
      <div className="feed">
        {!feed.length && (
          <p className="small muted">One line per lap.</p>
        )}
        {feed.map((row) => (
          <article key={row.id} className={`feed-row${row.source === 'measured' ? '' : ' from-agent'}`}>
            <span className="feed-lap">L{row.lap}</span>
            <Markdown text={row.text} />
            {row.events.some((e) => e.caveat) && (
              <p className="small muted">{row.events.filter((e) => e.caveat).map((e) => e.caveat).join('; ')}.</p>
            )}
          </article>
        ))}
        <div ref={endRef} />
      </div>
      {advanced && (
        <p className="small muted">
          Agent-written lines are outlined. Any line naming a driver or lap not in the session is dropped.
        </p>
      )}
    </div>
  )
}

function steadySummary(snapshot) {
  const leader = (snapshot.drivers || []).slice()
    .sort((a, b) => (a.position ?? 99) - (b.position ?? 99))[0]
  if (!leader) return 'No timing rows this lap.'
  return `Quiet lap. ${leader.code} leads, ${Math.round(100 * (leader.winProbability ?? 0))}% to win.`
}

/**
 * The one event a viewer most needs from this lap. A change at the front beats everything; then a
 * car leaving the timing, a big swing in the win chance, a stop, a place gained elsewhere.
 */
function mostImportant(events) {
  const rank = (e) => {
    if (e.kind === 'leader' || (e.kind === 'overtake' && e.detail?.to === 1)) return 0
    return { retirement: 1, safetyCar: 1, probability: 2, pit: 3, overtake: 4 }[e.kind] ?? 5
  }
  return events.slice().sort((a, b) => rank(a) - rank(b))[0]
}

/** The event in a few words, without "the model moved ...". */
function headline(event) {
  if (!event) return ''
  if (event.kind === 'probability' && event.detail) {
    const pct = (v) => `${Math.round((v ?? 0) * 100)}%`
    return `${event.code}'s win chance ${pct(event.detail.from)} → ${pct(event.detail.to)}`
  }
  return event.text.charAt(0).toUpperCase() + event.text.slice(1)
}

/**
 * Checks a generated line against the snapshot it claims to describe.
 *
 * A model writing race commentary will reach for a driver who is not in this session, or a lap
 * that has not happened, because those are the shapes it has seen most often. Every three-letter
 * code it used has to be one of the codes on track, and any lap it names has to exist.
 */
function trustworthy(text, snapshot) {
  if (!text) return false
  const codes = new Set((snapshot?.drivers || []).map((d) => d.code))
  const used = text.match(/\b[A-Z]{3}\b/g) || []
  const words = new Set(['THE', 'AND', 'FOR', 'NOT', 'BUT', 'ITS', 'WAS', 'ARE', 'HAS', 'LAP', 'EBM', 'WHO', 'OUT', 'ONE', 'TWO'])
  if (used.some((code) => !codes.has(code) && !words.has(code))) return false
  const laps = text.match(/\blap (\d+)\b/gi) || []
  return !laps.some((phrase) => Number(phrase.split(' ')[1]) > (snapshot?.lap ?? 0))
}
