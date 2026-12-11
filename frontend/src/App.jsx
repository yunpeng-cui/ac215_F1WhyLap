import { createContext, useContext, useEffect, useMemo, useState } from 'react'
import { NavLink, Navigate, Route, Routes, useLocation } from 'react-router-dom'
import { api } from './data/api.js'
import { THEMES, useTheme } from './data/theme.js'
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

// Primary navigation. Text only: the product's mark is typographic, and a row of glyphs next to
// short words read as decoration rather than as places to go. `agent` marks the one destination
// that gets the signal colour, because asking is the thing the rest of the app leads to.
const NAV = [
  { to: '/', label: 'Home', end: true },
  { to: '/pre-race', label: 'Pre-Race' },
  { to: '/live', label: 'Live' },
  { to: '/replay', label: 'Race Replay' },
  { to: '/agent', label: 'Race Agent', agent: true },
  { to: '/settings', label: 'Settings' },
]

// What the theme switch calls each theme
const THEME_LABELS = { dark: 'Dark', light: 'Light' }

// Routes that are a workspace rather than a page: they take the full width and the viewport height.
const WORKSPACES = ['/replay', '/live']

export default function App() {
  // Global state: race catalog, selected race / models / driver / lap, UI preferences
  const [races, setRaces] = useState([])
  const [catalogError, setCatalogError] = useState('')
  const [raceId, setRaceId] = useState('')
  // Empty until /api/models answers: the default pre-race model is the published artifact's, not the page's
  const [preRaceModelId, setPreRaceModelId] = useState('')
  const [preRaceModels, setPreRaceModels] = useState([])
  // One of the three release candidates, not a logistic baseline: those stay available in the
  // Developer Center for comparison but are not what the product offers.
  const [inRaceModelId, setInRaceModelId] = useState('inrace-condlogit-f0f1-v0.4')
  const [driverId, setDriverId] = useState('')
  const [lap, setLap] = useState(0)
  const [playbackSpeed, setPlaybackSpeed] = useState(() => Number(localStorage.getItem('whylap-playback-speed')) || 1)
  // Dark or light, remembered in this browser (data/theme.js)
  const [theme, setTheme] = useTheme()
  const { pathname } = useLocation()
  const workspace = WORKSPACES.includes(pathname)

  // Remember UI preferences in this browser between visits
  useEffect(() => { localStorage.setItem('whylap-playback-speed', String(playbackSpeed)) }, [playbackSpeed])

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

  useEffect(() => {
    const controller = new AbortController()
    api.models('preRace', { signal: controller.signal })
      .then((items) => {
        setPreRaceModels(items)
        setPreRaceModelId((current) => (current && items.some((m) => m.id === current) ? current : (items.find((m) => m.default) || items[0])?.id || ''))
      })
      .catch(() => {})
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
    races, race, raceId, changeRace, preRaceModelId, setPreRaceModelId, preRaceModels, inRaceModelId, setInRaceModelId,
    driverId, setDriverId, lap, setLap, catalogError,
    playbackSpeed, setPlaybackSpeed,
  }

  return (
    <AppCtx.Provider value={ctx}>
      <header className="topbar">
        <NavLink to="/" end className="brand" aria-label="WhyLap home">
          <span className="brand-name">Why<b>Lap</b></span>
        </NavLink>
        <nav className="nav" aria-label="Primary navigation">
          {NAV.map((item) => (
            <NavLink key={item.to} to={item.to} end={item.end} aria-label={item.label}
              className={({ isActive }) => `${isActive ? 'active' : ''}${item.agent ? ' nav-agent' : ''}`}>
              {item.agent && <span className="nav-agent-dot" aria-hidden="true" />}
              <span className="nav-label">{item.label}</span>
            </NavLink>
          ))}
        </nav>
        {/* Dark / light, at the top right of every page: the header is the one thing all routes
            share. Two labelled buttons rather than one icon that flips, so the control always
            says which theme is on and which the other one is. */}
        <div className="seg small theme-switch" role="group" aria-label="Colour theme">
          {THEMES.map((name) => (
            <button key={name} type="button" className={theme === name ? 'on' : ''} aria-pressed={theme === name}
              onClick={() => setTheme(name)}>
              {THEME_LABELS[name]}
            </button>
          ))}
        </div>
      </header>
      <main className={`main${workspace ? ' main-workspace' : ''}`}>
        {catalogError && <div className="notice error" title={catalogError}><b>Can’t reach the server.</b> Please try again in a moment.</div>}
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
      {!workspace && <footer className="footer">Historical predictions are not betting advice · <NavLink to="/about">Developer Center</NavLink></footer>}
    </AppCtx.Provider>
  )
}
