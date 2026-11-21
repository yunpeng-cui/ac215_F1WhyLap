import { useEffect, useRef, useState } from 'react'
import { Link } from 'react-router-dom'
import { useApp } from '../App.jsx'
import Markdown from '../components/Markdown.jsx'
import { AdvancedToggle, Card, Notice } from '../components/ui.jsx'
import { mlFamiliarity, useAdvanced } from '../data/mlFamiliarity.js'
import { useAgentPrefs } from '../data/agentPrefs.js'
import { api } from '../data/api.js'

// Example questions shown on an empty chat
const STARTERS = [
  'Who was the favourite before the race, and did they win?',
  'Why did the win chance change in the last few laps?',
  'What matters most for winning a race?',
  'How accurate are the predictions?',
]

// Shown while waiting: the real steps arrive with the answer (the endpoint is not streamed).
const PENDING_STAGES = ['Read app context', 'Agent plans which data it needs', 'Call the race data API', 'Write a grounded answer']

// Icon per step kind returned by the backend (context, llm plan, tool call, answer)
const STEP_ICON = { context: '◎', llm: '✦', tool: '⇄', answer: '✓' }

// Kept for this browser tab only: navigating to another page and back keeps the conversation.
const thread = { messages: [], pending: false }

// 850 -> "850 ms", 2300 -> "2.3 s"
function formatMs(ms) {
  if (ms == null) return ''
  return ms >= 1000 ? `${(ms / 1000).toFixed(1)} s` : `${ms} ms`
}

// Collapsible list of the agent's real steps: each tool call with endpoint, timing and a data preview
function WorkingFlow({ steps, open, onToggle, durationMs }) {
  const tools = steps.filter((step) => step.kind === 'tool').length
  return <div className="agent-flow">
    <button type="button" className="agent-flow-toggle" onClick={onToggle} aria-expanded={open}>
      <span>{open ? '▾' : '▸'} Working flow</span>
      <span className="muted">{steps.length} steps · {tools} API {tools === 1 ? 'call' : 'calls'} · {formatMs(durationMs)}</span>
    </button>
    {open && <ol className="astep-list">
      {steps.map((step, index) => <li key={index} className={`astep kind-${step.kind} ${step.status === 'error' ? 'is-error' : ''}`}>
        <span className="astep-icon" aria-hidden="true">{STEP_ICON[step.kind] || '•'}</span>
        <div className="astep-body">
          <div className="astep-head">
            <b>{step.title}</b>
            {step.endpoint && <code className="astep-endpoint">{step.endpoint}</code>}
            {step.durationMs != null && <span className="astep-time">{formatMs(step.durationMs)}</span>}
          </div>
          <div className="astep-summary">{step.status === 'error' && <span className="neg-t">Error · </span>}{step.summary}</div>
          {step.preview && <details className="astep-details"><summary>Response data</summary><pre>{step.preview}</pre></details>}
        </div>
      </li>)}
    </ol>}
  </div>
}

// Placeholder progress while waiting (the endpoint is not streamed): one stage every 1.6 s
function PendingFlow() {
  const [stage, setStage] = useState(0)
  useEffect(() => {
    const timer = setInterval(() => setStage((value) => Math.min(value + 1, PENDING_STAGES.length - 1)), 1600)
    return () => clearInterval(timer)
  }, [])
  return <div className="agent-flow pending" aria-live="polite">
    <ol className="astep-list">
      {PENDING_STAGES.map((label, index) => <li key={label} className={`astep ${index < stage ? 'done' : index === stage ? 'active' : 'waiting'}`}>
        <span className="astep-icon" aria-hidden="true">{index < stage ? '✓' : index === stage ? <span className="spinner" /> : '·'}</span>
        <div className="astep-body"><div className="astep-summary">{label}</div></div>
      </li>)}
    </ol>
  </div>
}

// Race Agent page: chat with the DeepSeek agent, optionally sending the race, lap and driver you are viewing
export default function Agent() {
  const { race, raceId, lap, driverId, preRaceModelId, inRaceModelId } = useApp()
  const [prefs] = useAgentPrefs()
  const [advanced] = useAdvanced()
  const [status, setStatus] = useState(null)
  const [statusError, setStatusError] = useState('')
  const [question, setQuestion] = useState('')
  const [messages, setThread] = useState(thread.messages)
  const [pending, setPending] = useState(thread.pending)
  const [useContext, setUseContext] = useState(prefs.useContext)
  // endRef: auto-scroll target. mounted: skip state updates after leaving the page
  const endRef = useRef(null)
  const mounted = useRef(true)

  // The conversation lives in `thread` so it survives leaving the page, even while an answer is on its way.
  const setMessages = (update) => {
    thread.messages = typeof update === 'function' ? update(thread.messages) : update
    if (mounted.current) setThread(thread.messages)
  }
  const setPendingBoth = (value) => {
    thread.pending = value
    if (mounted.current) setPending(value)
  }
  useEffect(() => {
    mounted.current = true
    return () => { mounted.current = false }
  }, [])

  // Ask the server whether the agent is configured (API key) and which tools it has
  useEffect(() => {
    const controller = new AbortController()
    api.agentStatus({ signal: controller.signal }).then(setStatus).catch((error) => error.name !== 'AbortError' && setStatusError(error.message))
    return () => controller.abort()
  }, [])

  // Keep the newest message in view
  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [messages, pending])

  // App state attached to each question (if enabled), so the agent knows what you are looking at
  const context = {
    raceId: raceId || undefined,
    raceName: race?.name,
    lap: lap > 0 ? lap : undefined,
    driverId: driverId || undefined,
    preRaceModelId,
    // Which in-race model the page is drawing. Without it the agent answered about whichever one
    // it had been compiled with, so the chart and the chat could disagree about the same car in
    // the same lap and nothing on screen would show it.
    inRaceModelId,
    // Settings -> Machine learning, so the answer uses words this viewer knows
    mlFamiliarity: mlFamiliarity(),
    // Asking *about* a race on this page is studying a finished one, so there is nothing to
    // withhold. The gated modes are set by the pages that follow a race as it unfolds; the limit
    // itself is enforced in the API's tool layer, not here.
    mode: 'analysis',
  }

  // Send: show the question, POST /api/agent/query with the last 8 turns, then show the answer + its steps
  const send = async (text) => {
    const q = text.trim()
    if (!q || pending) return
    const history = messages.filter((m) => !m.error).slice(-8).map((m) => ({ role: m.role, content: m.content }))
    setMessages((current) => [...current, { role: 'user', content: q }])
    setQuestion('')
    setPendingBoth(true)
    try {
      const result = await api.agentQuery({ question: q, context: useContext ? context : null, history })
      setMessages((current) => [...current, {
        role: 'assistant', content: result.answer, steps: result.steps, durationMs: result.durationMs,
        model: result.model, flowOpen: prefs.showFlow,
      }])
    } catch (error) {
      setMessages((current) => [...current, { role: 'assistant', content: error.message, error: true }])
    } finally {
      setPendingBoth(false)
    }
  }

  // Expand or collapse the working flow under one answer
  const toggleFlow = (index) => setMessages((current) => current.map((m, i) => (i === index ? { ...m, flowOpen: !m.flowOpen } : m)))
  const notConfigured = status && !status.configured

  const chat = (
    <Card className="agent-chat">
      <div className="agent-thread" aria-live="polite">
        {!messages.length && <div className="agent-empty"><span className="agent-mark">AI</span><h2>Ask WhyLap</h2>
          <div className="agent-starter-row" aria-label="Example questions">{STARTERS.map((prompt) => <button key={prompt} type="button" className="chip btn-chip" onClick={() => send(prompt)} disabled={pending || notConfigured}>{prompt}</button>)}</div>
        </div>}
        {messages.map((message, index) => message.role === 'user'
          ? <div key={index} className="agent-msg agent-msg-user">{message.content}</div>
          : <div key={index} className={`agent-msg agent-msg-agent ${message.error ? 'agent-msg-error' : ''}`}>
            {message.error ? <><b>Could not answer.</b> {message.content}</> : <Markdown text={message.content} />}
            {/* How the answer was put together is detail for the advanced view. */}
            {advanced && message.steps && <WorkingFlow steps={message.steps} open={message.flowOpen} onToggle={() => toggleFlow(index)} durationMs={message.durationMs} />}
          </div>)}
        {pending && <div className="agent-msg agent-msg-agent">{advanced
          ? <PendingFlow />
          : <span className="agent-thinking"><span className="spinner" aria-hidden="true" /> Thinking…</span>}</div>}
        <div ref={endRef} />
      </div>
      <form className="agent-composer" onSubmit={(event) => { event.preventDefault(); send(question) }}>
        <label className="sr-only" htmlFor="agent-question">Ask a race question</label>
        <textarea id="agent-question" value={question} maxLength={1000} onChange={(event) => setQuestion(event.target.value)}
          onKeyDown={(event) => { if (event.key === 'Enter' && !event.shiftKey) { event.preventDefault(); send(question) } }}
          placeholder="Ask about a race, a driver or a lap…" rows="2" disabled={notConfigured}
          title="Enter to send · Shift+Enter for a new line" />
        <button className="btn primary" type="submit" disabled={pending || !question.trim() || notConfigured}>{pending ? 'Working…' : 'Send'}</button>
      </form>
    </Card>
  )

  return <div className="stack">
    <div className="page-head">
      <h1>Race Agent</h1>
      <div className="head-tools">
        {useContext && race && <span className="pill" title="The race sent with your questions. Change it in Pre-Race or Race Replay.">{race.season} R{race.round} · {race.name}</span>}
        <AdvancedToggle />
      </div>
    </div>
    {statusError && <Notice kind="error" ><b>Agent unavailable.</b>{advanced ? ` ${statusError}` : ''}</Notice>}
    {/* The server's own reason when it has one: a key that is present but unusable is a different
        thing to fix than a missing one, and telling the operator to go set a variable that is
        already set is the slowest possible way to find that out. */}
    {notConfigured && (advanced
      ? <Notice kind="warning"><b>Agent not configured.</b> {status.problem
        ? <>{status.problem}. Questions cannot be answered until that is fixed.</>
        : <>This server has no DeepSeek API key, so questions cannot be answered yet.</>}</Notice>
      : <Notice kind="warning">The agent isn’t available right now.</Notice>)}
    {!advanced ? chat : (
      <div className="grid-2-1">
        {/* Left: conversation + composer */}
        {chat}
        {/* Right: context being sent + how the agent works */}
        <div className="stack">
          <Card title="Context sent with questions" right={<label className="check small"><input type="checkbox" checked={useContext} onChange={(event) => setUseContext(event.target.checked)} /> Attach</label>}>
            {useContext ? <dl className="context-list">
              <dt>Race</dt><dd>{race ? `${race.season} R${race.round} · ${race.name}` : 'None selected'}</dd>
              <dt>Replay lap</dt><dd>{context.lap ?? 'Not replaying'}</dd>
              <dt>Driver</dt><dd>{driverId || 'None selected'}</dd>
              <dt>Pre-race model</dt><dd>{preRaceModelId}</dd>
            </dl> : <p className="small muted">Questions are sent without the race you are viewing. Name the race in your question.</p>}
            <p className="small muted">Pick the race and lap in <Link to="/replay">Race Replay</Link> or <Link to="/pre-race">Pre-Race</Link>. During a replay the agent will not reveal later laps unless you ask for the result.</p>
          </Card>
          <Card title="How the agent works">
            <ol className="pipeline-list">
              <li><b>Frontend</b> sends your question and context to <code>POST /api/agent/query</code></li>
              <li><b>FastAPI gateway</b> validates it and starts the agent</li>
              <li><b>Agent</b> ({status?.model || 'DeepSeek'}) decides which tools it needs</li>
              <li><b>Tools</b> call the existing race data endpoints and project docs</li>
              <li><b>Answer</b> is written from that evidence; every step is returned</li>
            </ol>
            {status?.tools && <p className="small muted">{status.tools.length} tools: {status.tools.join(', ')}</p>}
          </Card>
        </div>
      </div>
    )}
  </div>
}
