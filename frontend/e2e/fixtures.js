import { test as base, expect } from '@playwright/test'

/**
 * The browser's own complaints, asserted at the end of every test.
 *
 * This is most of why a browser-level suite is worth having. The API tests call endpoints and
 * read JSON; the Vitest suite calls functions. Neither of them can see a component that throws
 * during render, a bundle that fails to parse, or a page that renders perfectly while a request
 * behind it 500s - all of which leave the markup these specs assert on looking entirely correct.
 *
 * `auto: true` so a spec does not have to ask for it. A check nobody remembers to opt into is a
 * check that is not running.
 *
 * Only two things fail a test here:
 *   - an uncaught exception in the page (`pageerror`), which is always a defect; and
 *   - a 5xx from our own API, which is the server breaking rather than the page asking wrongly.
 * Console `error()` output is collected and attached to the report but not asserted on: React
 * and the browser both write there for things that are not failures, and a check that cries
 * wolf gets switched off within a week.
 *
 * A test that deliberately injects a server failure - to see how the page reports it - declares
 * it with `tolerateServerError(pattern)`. Made explicit rather than inferred: a stubbed response
 * and a real one are indistinguishable from this side, so the alternative was to stop counting
 * any 5xx that a route handler had touched, which would also stop counting the real ones in the
 * same test. This caught the fixture catching itself on the first run, which is roughly the
 * point of it.
 */
export const test = base.extend({
  browserProblems: [async ({ page }, use, testInfo) => {
    const pageErrors = []
    const consoleErrors = []
    const serverErrors = []
    const tolerated = []

    page.on('pageerror', (error) => pageErrors.push(error.stack || error.message))
    page.on('console', (message) => {
      if (message.type() === 'error') consoleErrors.push(message.text())
    })
    page.on('response', (response) => {
      if (response.status() >= 500) serverErrors.push(`${response.status()} ${response.url()}`)
    })

    await use({
      pageErrors,
      consoleErrors,
      serverErrors,
      // Say which URLs this test is deliberately breaking, and why it is not a defect.
      tolerateServerError: (pattern) => tolerated.push(pattern),
    })

    if (consoleErrors.length) {
      await testInfo.attach('console-errors', { body: consoleErrors.join('\n'), contentType: 'text/plain' })
    }
    expect(pageErrors, 'uncaught exceptions in the page').toEqual([])
    const unexpected = serverErrors.filter((entry) => !tolerated.some((p) => p.test(entry)))
    expect(unexpected, 'server errors behind the page').toEqual([])
  }, { auto: true }],
})

export { expect }
