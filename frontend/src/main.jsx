import React from 'react'
import ReactDOM from 'react-dom/client'
import { BrowserRouter } from 'react-router-dom'
import App from './App.jsx'
import './styles.css'

// Entry point loaded by index.html: mount <App /> into <div id="root">.
// StrictMode adds dev-only checks; BrowserRouter makes pages follow the URL (/replay, /pre-race, ...)
ReactDOM.createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <BrowserRouter>
      <App />
    </BrowserRouter>
  </React.StrictMode>
)
