import { createContext, useContext, useMemo, useState } from 'react'
import { NavLink, Route, Routes } from 'react-router-dom'
import { RACES, simulateRace } from './data/mock.js'
import Overview from './pages/Overview.jsx'
import PreRace from './pages/PreRace.jsx'
import Replay from './pages/Replay.jsx'
import AskAI from './pages/AskAI.jsx'
import Evaluation from './pages/Evaluation.jsx'
import DataPage from './pages/DataPage.jsx'

const AppCtx = createContext(null)
export const useApp = () => useContext(AppCtx)

const NAV = [
  { to: '/', label: 'Overview', end: true },
  { to: '/pre-race', label: 'Pre race' },
  { to: '/replay', label: 'Replay' },
  { to: '/ask', label: 'Ask AI' },
  { to: '/evaluation', label: 'Evaluation' },
  { to: '/data', label: 'Data' },
]

export default function App() {
  const [raceId, setRaceId] = useState(RACES[0].id)
  const [lap, setLap] = useState(0)
  const [driver, setDriver] = useState('NOR')
  const [mode, setMode] = useState('fan') // 'new' | 'fan'

  const sim = useMemo(() => simulateRace(RACES.find((r) => r.id === raceId)), [raceId])

  const changeRace = (id) => {
    setRaceId(id)
    setLap(0)
  }

  const ctx = { raceId, changeRace, sim, lap, setLap, driver, setDriver, mode, setMode }

  return (
    <AppCtx.Provider value={ctx}>
      <div className="wf-banner">
        Wireframe · mock data
      </div>
      <header className="topbar">
        <div className="brand">
          <span className="logo">F1</span>
          <div className="brand-name">F1 WhyLap</div>
        </div>
        <nav className="nav">
          {NAV.map((n) => (
            <NavLink key={n.to} to={n.to} end={n.end} className={({ isActive }) => (isActive ? 'active' : '')}>
              {n.label}
            </NavLink>
          ))}
        </nav>
        <div className="top-controls">
          <select value={raceId} onChange={(e) => changeRace(e.target.value)} aria-label="Select race">
            {RACES.map((r) => (
              <option key={r.id} value={r.id}>
                {r.season} R{r.round} · {r.name}
              </option>
            ))}
          </select>
          <div className="seg" role="group" aria-label="Explanation depth">
            <button className={mode === 'new' ? 'on' : ''} onClick={() => setMode('new')}>
              New fan
            </button>
            <button className={mode === 'fan' ? 'on' : ''} onClick={() => setMode('fan')}>
              Expert
            </button>
          </div>
        </div>
      </header>
      <main className="main">
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/pre-race" element={<PreRace />} />
          <Route path="/replay" element={<Replay />} />
          <Route path="/ask" element={<AskAI />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/data" element={<DataPage />} />
        </Routes>
      </main>
      <footer className="footer">AC215 · F1 WhyLap</footer>
    </AppCtx.Provider>
  )
}
