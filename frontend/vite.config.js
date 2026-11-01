import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// Vite: dev server (npm run dev) and production build (npm run build -> dist/)
export default defineConfig({
  plugins: [react()], // JSX support + hot reload
  server: {
    port: 5173,
    open: false,
    proxy: { '/api': 'http://127.0.0.1:8000' }, // dev only: forward /api to the local FastAPI (no CORS)
  },
})
