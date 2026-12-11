import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App.jsx'
import { applyTheme, readTheme } from './data/theme.js'
import './styles.css'

// The saved colour theme goes on <html> before anything is drawn, so a light page never flashes dark
applyTheme(readTheme())

// Entry point loaded by index.html: mount <App /> into <div id="root">.
// StrictMode adds dev-only checks; BrowserRouter makes pages follow the URL (/replay, /pre-race, ...)
ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </React.StrictMode>
)
