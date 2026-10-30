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

// Shared app state through React context: any page calls useApp() instead of receiving props
const AppCtx = createContext(null)
export const useApp = () => useContext(AppCtx)

// Sidebar entries. `end` makes Home active only on exactly "/"
const NAV = [
  { to: '/', label: 'Home', icon: '⌂', end: true },
  { to: '/pre-race', label: 'Pre-Race', icon: '◉' },
  { to: '/replay', label: 'Race Replay', icon: '↻' },
  { to: '/agent', label: 'Race Agent', icon: '✦' },
  { to: '/settings', label: 'Settings', icon: '⚙' },
]

export default function App() {
  // Global state: race catalog, selected race / models / driver / lap, UI preferences
  const [races, setRaces] = useState([])
  const [catalogError, setCatalogError] = useState('')
  const [raceId, setRaceId] = useState('')
  const [preRaceModelId, setPreRaceModelId] = useState('original')
  const [inRaceModelId] = useState('inrace-logreg-v0.2')
  const [driverId, setDriverId] = useState('')
  const [lap, setLap] = useState(0)
  const [playbackSpeed, setPlaybackSpeed] = useState(() => Number(localStorage.getItem('whylap-playback-speed')) || 1)
  const [navExpanded, setNavExpanded] = useState(() => localStorage.getItem('whylap-nav-expanded') === 'true')

  // Remember UI preferences in this browser between visits
  useEffect(() => { localStorage.setItem('whylap-playback-speed', String(playbackSpeed)) }, [playbackSpeed])
  useEffect(() => { localStorage.setItem('whylap-nav-expanded', String(navExpanded)) }, [navExpanded])

  // First load: fetch the race list from the API and preselect a race that has a pre-race forecast.
  // AbortController cancels the request if the app unmounts.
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

  // Selected race object, recomputed only when races or raceId change
  const race = useMemo(() => races.find((item) => item.raceId === raceId) || null, [races, raceId])
  // Switching race resets driver and lap, so pages never show a stale selection
  const changeRace = (nextRaceId) => {
    setRaceId(nextRaceId)
    setDriverId('')
    setLap(0)
  }
  // Everything pages can read or change through useApp()
  const ctx = {
    races, race, raceId, changeRace, preRaceModelId, setPreRaceModelId, inRaceModelId,
    driverId, setDriverId, lap, setLap, catalogError,
    playbackSpeed, setPlaybackSpeed,
  }

  // Layout: source banner, sidebar nav, page area (React Router picks the page from the URL), footer
  return (
    <AppCtx.Provider value={ctx}>
      <div className="source-banner">Historical analysis · exported model artifacts · no live session connected</div>
      <header className={`topbar ${navExpanded ? '' : 'nav-collapsed'}`}>
        <div className="brand">
          <span className="logo">F1</span>
          <div><div className="brand-name">WhyLap</div><div className="brand-sub">Every prediction has a point in time.</div></div>
        </div>
        <nav className="nav" aria-label="Primary navigation">
          {NAV.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end} title={item.label} aria-label={item.label} className={({ isActive }) => (isActive ? 'active' : '')}>
              <span className="nav-icon" aria-hidden="true">{item.icon}</span><span className="nav-label">{item.label}</span>
            </NavLink>
          ))}
        </nav>
        <button className="nav-toggle" type="button" onClick={() => setNavExpanded((value) => !value)} aria-expanded={navExpanded} aria-label={navExpanded ? 'Collapse navigation' : 'Expand navigation'}>
          {navExpanded ? 'Collapse' : 'Expand'}
        </button>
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
