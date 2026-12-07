import { defineConfig } from 'vite'
import react from '@vitejs/plugin-react'
import process from 'node:process'

// https://vite.dev/config/
// VITE_BASE is the sub-path the site is served from. GitHub Pages serves this
// repo at /QuantAnomalies/, so the Pages workflow sets it; locally it stays "/".
export default defineConfig({
  base: process.env.VITE_BASE || '/',
  plugins: [react()],
})
