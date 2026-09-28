import { Card } from '../components/ui.jsx'

const SOURCES = [
  { name: 'FastF1', coverage: '2018 onward', url: 'https://docs.fastf1.dev/index.html', status: 'Primary' },
  { name: 'OpenF1', coverage: '2023 onward · live', url: 'https://openf1.org/', status: 'Future' },
  { name: 'FIA entry lists', coverage: 'Per event', url: 'https://www.fia.com/documents', status: 'Reference' },
]

const STEPS = ['Ingest', 'Store', 'Features', 'Models', 'Explain', 'Serve']

export default function DataPage() {
  return (
    <div className="stack">
      <div className="page-head">
        <h1>Data</h1>
      </div>

      <div className="grid-3">
        {SOURCES.map((s) => (
          <Card key={s.name} title={s.name} right={<span className={`pill ${s.status === 'Future' ? '' : 'pill-green'}`}>{s.status}</span>}>
            <div className="small">{s.coverage}</div>
            <a href={s.url} target="_blank" rel="noreferrer" className="small muted">
              {s.url}
            </a>
          </Card>
        ))}
      </div>

      <Card title="Pipeline">
        <div className="arch">
          {STEPS.map((t, i) => (
            <div key={t} className="arch-step">
              <div className="arch-box">
                <b>{t}</b>
              </div>
              {i < STEPS.length - 1 && <div className="arch-arrow">→</div>}
            </div>
          ))}
        </div>
      </Card>
    </div>
  )
}
