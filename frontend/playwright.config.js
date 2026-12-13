import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { defineConfig, devices } from '@playwright/test'

const here = path.dirname(fileURLToPath(import.meta.url))
const repoRoot = path.resolve(here, '..')
const apiDir = path.join(repoRoot, 'src', 'api-service')

// One origin, not two.
//
// The deployed service serves the built bundle itself - `FRONTEND_DIST` in `main.py` - and
// answers `/api` on the same host. Driving the Vite dev server and its proxy instead would test
// a shape that is never shipped, and would hide anything the production build does differently
// from the dev transform, which is where a bundler problem actually lives.
//
// Not port 8000: the local API in `docs/guides/demo.md` uses that one, and a stale process already
// listening there is exactly the thing these tests must not quietly be run against.
const PORT = Number(process.env.WHYLAP_E2E_PORT || 8111)
const BASE_URL = `http://127.0.0.1:${PORT}`

export default defineConfig({
  testDir: './e2e',
  // A replay journey is slower than a unit test, and legitimately so: it waits for laps.
  timeout: 90_000,
  expect: { timeout: 15_000 },
  // One API process reading one set of artifacts off disk. Parallel workers would race each
  // other's playback state for no gain - there are a handful of specs, not hundreds.
  fullyParallel: false,
  workers: 1,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI
    ? [['list'], ['junit', { outputFile: 'e2e-results/junit.xml' }],
       ['html', { outputFolder: 'e2e-results/html', open: 'never' }]]
    : [['list']],
  outputDir: 'e2e-results/artifacts',
  use: {
    baseURL: BASE_URL,
    trace: 'retain-on-failure',
    screenshot: 'only-on-failure',
    video: 'retain-on-failure',
  },
  projects: [{ name: 'chromium', use: { ...devices['Desktop Chrome'] } }],
  webServer: {
    // The build is part of the server. These tests are about the bundle a browser is actually
    // served, so running them against a `dist/` left over from last week would pass while the
    // shipped page was broken - which is the one failure a browser-level suite exists to catch.
    command: `npm run build && uv run --directory "${apiDir}" uvicorn main:app --host 127.0.0.1 --port ${PORT}`,
    url: `${BASE_URL}/api/health`,
    // Never reuse. A server already up is a server whose `dist/` was built from other code.
    reuseExistingServer: false,
    timeout: 240_000,
    stdout: 'pipe',
    stderr: 'pipe',
    env: {
      WHYLAP_FRONTEND_DIST: path.join(here, 'dist'),
      WHYLAP_ARTIFACT_ROOT: path.join(repoRoot, 'data', 'artifacts'),
      WHYLAP_EXPLANATION_ROOT: path.join(repoRoot, 'data', 'artifacts', 'explanations'),
      WHYLAP_PROCESSED_ROOT: path.join(repoRoot, 'data', 'processed', 'v0.4'),
    },
  },
})
