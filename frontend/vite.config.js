import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Vite: dev server (npm run dev) and production build (npm run build -> dist/)
export default defineConfig({
  plugins: [react()], // JSX support + hot reload
  server: {
    port: 5173,
    open: false,
    // dev only: forward /api to the local FastAPI (no CORS). WHYLAP_API_PROXY points it elsewhere,
    // e.g. at a second API started on another port while the usual one keeps running.
    proxy: { '/api': process.env.WHYLAP_API_PROXY || 'http://127.0.0.1:8000' },
  },
})
