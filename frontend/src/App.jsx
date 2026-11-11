import { createContext, useContext, useEffect, useMemo, useState } from 'react'
import { NavLink, Navigate, Route, Routes } from 'react-router-dom'
import { api } from './data/api.js'
import Overview from './pages/Overview.jsx'
import PreRace from './pages/PreRace.jsx'
import Live from './pages/Live.jsx'
import SimulatedLive from './pages/SimulatedLive.jsx'
import Evaluation from './pages/Evaluation.jsx'
import DataPage from './pages/DataPage.jsx'
import Agent from './pages/Agent.jsx'
import Settings from './pages/Settings.jsx'

// Shared app state through React context: any page calls useApp() instead of receiving props
const AppCtx = createContext(null)
export const useApp = () => useContext(AppCtx)

/**
 * A single-seater in side profile, for the pre-race forecast.
 *
 * Drawn rather than set as an emoji: the rest of the navigation is monochrome glyphs, and an
 * emoji would arrive in whatever colour and weight the platform felt like. This inherits
 * `currentColor`, so it darkens with the active state and follows the theme like its neighbours.
 */
const CarIcon = () => (
  <svg viewBox="0 0 24 14" width="1em" height="1em" fill="currentColor" focusable="false">
    {/* rear wing, body with cockpit, nose */}
    <path d="M1 3h3.2v1.5H2.4L1 3Z" />
    <path d="M4.6 8.2c0-1.5.9-2.6 2.3-2.9l3.4-.7c.7-.15 1-.5 1.6-.5h1.5c.7 0 1 .5 1.2 1l.4 1 3.6.6c1.4.25 2.4.9 2.9 1.6l.6.9h-2.1a2.6 2.6 0 0 0-5 0h-4.8a2.6 2.6 0 0 0-5 0H4.1l.5-1Z" />
    {/* wheels */}
    <circle cx="7.6" cy="10.4" r="2.4" />
    <circle cx="18.4" cy="10.4" r="2.4" />
  </svg>
)

// Sidebar entries. `end` makes Home active only on exactly "/"
const NAV = [
  { to: '/', label: 'Home', icon: '⌂', end: true },
  { to: '/pre-race', label: 'Pre-Race', icon: <CarIcon /> },
  { to: '/live', label: 'Live', icon: '◎' },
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
  // One of the three release candidates, not a logistic baseline: those stay available in the
  // Developer Center for comparison but are not what the product offers.
  const [inRaceModelId, setInRaceModelId] = useState('inrace-condlogit-f0f1-v0.4')
  const [driverId, setDriverId] = useState('')
  const [lap, setLap] = useState(0)
  const [playbackSpeed, setPlaybackSpeed] = useState(() => Number(localStorage.getItem('whylap-playback-speed')) || 1)
  const [navExpanded, setNavExpanded] = useState(() => localStorage.getItem('whylap-nav-expanded') === 'true')

  // Remember UI preferences in this browser between visits
  useEffect(() => { localStorage.setItem('whylap-playback-speed', String(playbackSpeed)) }, [playbackSpeed])
  useEffect(() => { localStorage.setItem('whylap-nav-expanded', String(navExpanded)) }, [navExpanded])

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
    races, race, raceId, changeRace, preRaceModelId, setPreRaceModelId, inRaceModelId, setInRaceModelId,
    driverId, setDriverId, lap, setLap, catalogError,
    playbackSpeed, setPlaybackSpeed,
  }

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
          <Route path="/live" element={<Live />} />
          {/* One replay, not two. "Race Replay" and "watch as if live" had grown into the same
              page with different controls, so the live-paced one is now what /replay serves and
              the old route redirects onto it rather than quietly showing a second version.
              `Replay.jsx` is still in the tree and no longer routed - see the note in its
              header before deleting it. */}
          <Route path="/live/simulated" element={<Navigate to="/replay" replace />} />
          <Route path="/replay" element={<SimulatedLive />} />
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
