// Minimal Markdown for agent answers: paragraphs, headings, lists, tables, links, emphasis and code.
// Builds React elements only (no innerHTML), so model output can never inject markup.

// Common inline Markdown. Links are restricted to safe web/mail protocols; everything else stays
// literal text. This intentionally does not render raw HTML from a model response.
function inline(text, keyPrefix) {
  const parts = text.split(/(\*\*[^*]+\*\*|`[^`]+`|\[[^\]]+\]\([^)]+\)|(?<!\*)\*[^*\n]+\*(?!\*)|_[^_\n]+_)/g).filter(Boolean)
  return parts.map((part, index) => {
    const key = `${keyPrefix}-${index}`
    if (part.startsWith('**') && part.endsWith('**')) return <strong key={key}>{part.slice(2, -2)}</strong>
    if (part.startsWith('`') && part.endsWith('`')) return <code key={key}>{part.slice(1, -1)}</code>
    const link = part.match(/^\[([^\]]+)\]\(([^)]+)\)$/)
    if (link && /^(https?:|mailto:)/i.test(link[2])) {
      return <a key={key} href={link[2]} target="_blank" rel="noreferrer">{link[1]}</a>
    }
    if ((part.startsWith('*') && part.endsWith('*')) || (part.startsWith('_') && part.endsWith('_'))) {
      return <em key={key}>{part.slice(1, -1)}</em>
    }
    return part
  })
}

// Split a table row into cells; detect the |---| line under a table header
const cells = (line) => line.trim().replace(/^\||\|$/g, '').split('|').map((cell) => cell.trim())
const isTableRule = (line) => /^\s*\|?\s*:?-{2,}/.test(line)

// Walk the lines and build blocks: table, heading, list, otherwise paragraph
export default function Markdown({ text }) {
  const lines = (text || '').split('\n')
  const blocks = []
  let i = 0
  while (i < lines.length) {
    const line = lines[i]
    if (!line.trim()) { i += 1; continue }
    if (line.trim().startsWith('```')) {
      const language = line.trim().slice(3).trim()
      const body = []
      i += 1
      while (i < lines.length && !lines[i].trim().startsWith('```')) { body.push(lines[i]); i += 1 }
      if (i < lines.length) i += 1
      blocks.push(<pre key={blocks.length}><code data-language={language || undefined}>{body.join('\n')}</code></pre>)
      continue
    }
    if (line.trim().startsWith('|') && isTableRule(lines[i + 1] || '')) {
      const head = cells(line)
      const rows = []
      i += 2
      while (i < lines.length && lines[i].trim().startsWith('|')) { rows.push(cells(lines[i])); i += 1 }
      const k = blocks.length
      blocks.push(<div className="table-scroll" key={k}><table className="table md-table"><thead><tr>{head.map((cell, c) => <th key={c}>{inline(cell, `${k}h${c}`)}</th>)}</tr></thead><tbody>{rows.map((row, r) => <tr key={r}>{row.map((cell, c) => <td key={c}>{inline(cell, `${k}r${r}c${c}`)}</td>)}</tr>)}</tbody></table></div>)
      continue
    }
    const heading = line.match(/^#{1,4}\s+(.*)/)
    if (heading) { blocks.push(<h4 key={blocks.length}>{inline(heading[1], `h${i}`)}</h4>); i += 1; continue }
    const listMatch = line.match(/^\s*([-*•]|\d+\.)\s+/)
    if (listMatch) {
      const ordered = /\d/.test(listMatch[1])
      const items = []
      while (i < lines.length && /^\s*([-*•]|\d+\.)\s+/.test(lines[i])) {
        items.push(lines[i].replace(/^\s*([-*•]|\d+\.)\s+/, ''))
        i += 1
      }
      const k = blocks.length
      const Tag = ordered ? 'ol' : 'ul'
      blocks.push(<Tag key={k}>{items.map((item, n) => <li key={n}>{inline(item, `${k}-${n}`)}</li>)}</Tag>)
      continue
    }
    const paragraph = []
    while (i < lines.length && lines[i].trim() && !/^\s*([-*•]|\d+\.)\s+|^#{1,4}\s|^\s*\||^\s*```/.test(lines[i])) {
      paragraph.push(lines[i].trim())
      i += 1
    }
    if (!paragraph.length) { paragraph.push(line.trim()); i += 1 }
    blocks.push(<p key={blocks.length}>{inline(paragraph.join(' '), `p${i}`)}</p>)
  }
  return <div className="md">{blocks}</div>
}
