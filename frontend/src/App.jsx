import { createContext, useContext, useEffect, useMemo, useState } from 'react'
import { NavLink, Route, Routes } from 'react-router-dom'
import { api } from './data/api.js'
import Overview from './pages/Overview.jsx'
import PreRace from './pages/PreRace.jsx'
import Replay from './pages/Replay.jsx'
import Evaluation from './pages/Evaluation.jsx'
import DataPage from './pages/DataPage.jsx'
import Agent from './pages/Agent.jsx'
import Settings from './pages/Settings.jsx'

const AppCtx = createContext(null)
export const useApp = () => useContext(AppCtx)

const NAV = [
  { to: '/', label: 'Home', end: true },
  { to: '/pre-race', label: 'Pre-Race' },
  { to: '/replay', label: 'Race Replay' },
  { to: '/agent', label: 'Race Agent' },
  { to: '/settings', label: 'Settings' },
]

export default function App() {
  const [races, setRaces] = useState([])
  const [catalogError, setCatalogError] = useState('')
  const [raceId, setRaceId] = useState('')
  const [preRaceModelId, setPreRaceModelId] = useState('original')
  const [inRaceModelId] = useState('inrace-logreg-v0.2')
  const [driverId, setDriverId] = useState('')
  const [lap, setLap] = useState(0)
  const [playbackSpeed, setPlaybackSpeed] = useState(() => Number(localStorage.getItem('whylap-playback-speed')) || 1)
  const [showModelNotes, setShowModelNotes] = useState(() => localStorage.getItem('whylap-model-notes') !== 'false')

  useEffect(() => { localStorage.setItem('whylap-playback-speed', String(playbackSpeed)) }, [playbackSpeed])
  useEffect(() => { localStorage.setItem('whylap-model-notes', String(showModelNotes)) }, [showModelNotes])

  useEffect(() => {
    const controller = new AbortController()
    api.races({ signal: controller.signal })
      .then((items) => {
        setRaces(items)
        setRaceId((current) => current || items.find((race) => race.capabilities.preRace)?.raceId || items[0]?.raceId || '')
      })
      .catch((error) => {
        if (error.name !== 'AbortError') setCatalogError(error.message)
      })
    return () => controller.abort()
  }, [])

  const race = useMemo(() => races.find((item) => item.raceId === raceId) || null, [races, raceId])
  const changeRace = (nextRaceId) => {
    setRaceId(nextRaceId)
    setDriverId('')
    setLap(0)
  }
  const ctx = {
    races, race, raceId, changeRace, preRaceModelId, setPreRaceModelId, inRaceModelId,
    driverId, setDriverId, lap, setLap, catalogError,
    playbackSpeed, setPlaybackSpeed, showModelNotes, setShowModelNotes,
  }

  return (
    <AppCtx.Provider value={ctx}>
      <div className="source-banner">Historical analysis · exported model artifacts · no live session connected</div>
      <header className="topbar">
        <div className="brand">
          <span className="logo">F1</span>
          <div><div className="brand-name">WhyLap</div><div className="brand-sub">Every prediction has a point in time.</div></div>
        </div>
        <nav className="nav" aria-label="Primary navigation">
          {NAV.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end} className={({ isActive }) => (isActive ? 'active' : '')}>
              {item.label}
            </NavLink>
          ))}
        </nav>
        <select value={raceId} onChange={(event) => changeRace(event.target.value)} aria-label="Select historical race" disabled={!races.length}>
          {!races.length && <option>Loading race catalog…</option>}
          {races.map((item) => (
            <option key={item.raceId} value={item.raceId}>
              {item.season} R{item.round} · {item.name}
            </option>
          ))}
        </select>
      </header>
      <main className="main">
        {catalogError && <div className="notice error"><b>API unavailable.</b> {catalogError} Start the read-only API and retry.</div>}
        <Routes>
          <Route path="/" element={<Overview />} />
          <Route path="/pre-race" element={<PreRace />} />
          <Route path="/replay" element={<Replay />} />
          <Route path="/agent" element={<Agent />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="/evaluation" element={<Evaluation />} />
          <Route path="/about" element={<DataPage />} />
        </Routes>
      </main>
      <footer className="footer">AC215 · WhyLap MS2 · historical predictions are not betting advice · <NavLink to="/about">Developer Center</NavLink></footer>
    </AppCtx.Provider>
  )
}
