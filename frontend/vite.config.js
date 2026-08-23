import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'

// https://vite.dev/config/
export default defineConfig({
  plugins: [react()],
  // Pinned: api.js hardcodes localhost:8000, and a drifting dev port made it
  // ambiguous which app was hitting the backend. strictPort fails loudly on a
  // collision instead of silently landing on 5174/5175.
  server: { port: 5173, strictPort: true },
})
