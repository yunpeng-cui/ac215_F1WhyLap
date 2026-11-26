import { defineConfig } from 'vite'

// Separate from vite.config.js so the dev server's proxy and plugins stay out of the test run.
// jsdom because a few modules touch `localStorage`; nothing here renders a component yet.
export default defineConfig({
  test: {
    environment: 'jsdom',
    include: ['src/**/*.test.{js,jsx}'],
    coverage: { reporter: ['text', 'lcov'], include: ['src/data/**'] },
  },
})
