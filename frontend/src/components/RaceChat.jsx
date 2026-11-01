import { useEffect, useRef, useState } from 'react'
import { api } from '../data/api.js'
import { agentContext } from '../data/agentContext.js'
import Markdown from './Markdown.jsx'

/**
 * Ask about the session that is on screen.
 *
 * Separate from the commentary feed, and deliberately so: the feed is the race talking to you on
 * its own schedule, and this is you asking a question. Mixing them meant a question and the next
 * lap's line landed in the same column a second apart, and neither read as a reply to anything.
 *
 * It shares one thing with the feed, and must: the context. Both send the same race, lap and
 * mode, so the limits the API applies are the same for both. A chat gated more loosely than the
 * feed would just be the way to ask for what the feed will not say.
 */
export default function RaceChat({ snapshot, activeModel, mode = 'live', raceId }) {
  const [question, setQuestion] = useState('')
  const [chat, setChat] = useState([])
  const [asking, setAsking] = useState(false)
  const endRef = useRef(null)

  useEffect(() => { endRef.current?.scrollIntoView({ behavior: 'smooth', block: 'end' }) }, [chat, asking])

  const ask = async (event) => {
    event.preventDefault()
    const text = question.trim()
    if (!text || asking) return
    setQuestion('')
    setChat((current) => [...current, { role: 'user', content: text }])
    setAsking(true)
    try {
      const result = await api.agentQuery({
        question: text,
        context: agentContext({ snapshot, activeModel, mode, raceId }),
        history: chat.slice(-6).map((m) => ({ role: m.role, content: m.content })),
      })
      setChat((current) => [...current, { role: 'assistant', content: result.answer }])
    } catch (error) {
      setChat((current) => [...current, { role: 'assistant', content: `Could not answer: ${error.message}`, error: true }])
    } finally {
      setAsking(false)
    }
  }

  return (
    <div className="race-chat">
      <div className="chat-log">
        {!chat.length && (
          <p className="small muted">
            Ask about the session on screen — who the models disagree about, what changed at a
            lap, how a driver has gone recently. The agent reads the same data the page draws and
            cannot see past the current lap.
          </p>
        )}
        {chat.map((message, i) => (
          <article key={i} className={`chat-row ${message.role}${message.error ? ' error' : ''}`}>
            <span className="chat-who">{message.role === 'user' ? 'You' : 'Agent'}</span>
            {message.role === 'assistant' && !message.error
              ? <Markdown text={message.content} />
              : <p>{message.content}</p>}
          </article>
        ))}
        {asking && <p className="small muted chat-thinking">Thinking…</p>}
        <div ref={endRef} />
      </div>
      <form className="chat-input" onSubmit={ask}>
        <input
          value={question}
          onChange={(e) => setQuestion(e.target.value)}
          placeholder={asking ? 'Thinking…' : 'Ask about this session'}
          disabled={asking}
          aria-label="Ask the race agent"
        />
        <button className="btn" type="submit" disabled={asking || !question.trim()}>Ask</button>
      </form>
    </div>
  )
}
