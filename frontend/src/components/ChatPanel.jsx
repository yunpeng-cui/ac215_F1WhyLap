import { useEffect, useRef, useState } from 'react'
import { useApp } from '../App.jsx'
import { SUGGESTIONS, answer } from '../data/chat.js'

// LEGACY (first wireframe): chat box used by AskAI. Answers come from templates in data/chat.js, no LLM
export default function ChatPanel({ compact = false }) {
  const app = useApp()
  const [msgs, setMsgs] = useState([
    { role: 'ai', text: 'Ask me about this race.', sources: [] },
  ])
  const [input, setInput] = useState('')
  const [typing, setTyping] = useState(false)
  const endRef = useRef(null)

  useEffect(() => {
    endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'nearest' })
  }, [msgs, typing])

  // Show the question, then a short fake 'typing' delay before the templated answer
  const send = (text) => {
    const t = text.trim()
    if (!t) return
    setMsgs((m) => [...m, { role: 'user', text: t, ctx: `Lap ${app.lap} · ${app.driver}` }])
    setInput('')
    setTyping(true)
    setTimeout(() => {
      setMsgs((m) => [...m, { role: 'ai', ...answer(t, app) }])
      setTyping(false)
    }, 450)
  }

  return (
    <div className={`chat ${compact ? 'compact' : ''}`}>
      <div className="chat-msgs">
        {msgs.map((m, i) => (
          <div key={i} className={`msg ${m.role}`}>
            {m.ctx && <div className="msg-ctx">{m.ctx}</div>}
            <div className="bubble">{m.text}</div>
            {m.sources?.length > 0 && (
              <div className="sources">
                {m.sources.map((s) => (
                  <span key={s} className="chip">
                    {s}
                  </span>
                ))}
              </div>
            )}
          </div>
        ))}
        {typing && (
          <div className="msg ai">
            <div className="bubble typing">
              <span />
              <span />
              <span />
            </div>
          </div>
        )}
        <div ref={endRef} />
      </div>
      <div className="suggest">
        {SUGGESTIONS.slice(0, compact ? 3 : 6).map((s) => (
          <button key={s} className="chip btn-chip" onClick={() => send(s)}>
            {s}
          </button>
        ))}
      </div>
      <form
        className="chat-input"
        onSubmit={(e) => {
          e.preventDefault()
          send(input)
        }}
      >
        <input value={input} onChange={(e) => setInput(e.target.value)} placeholder="Ask a question" />
        <button type="submit" className="btn primary">
          Ask
        </button>
      </form>
    </div>
  )
}
