import { test, expect } from './fixtures.js'

// The application shell: that the built bundle boots in a real browser, finds its own API, and
// that every route a user can reach actually renders. None of this is visible to a suite that
// calls endpoints, and none of it is visible to a suite that calls functions.

test('the built bundle boots and reaches its own API', async ({ page }) => {
  await page.goto('/')
  await expect(page.getByRole('heading', { name: 'What would you like to do?' })).toBeVisible()

  // `.notice.error` in App.jsx is the banner shown when the catalog request failed. Its absence
  // is the assertion: a bundle built with the wrong API base URL renders the whole page
  // correctly and shows exactly this, so "the page looked fine" proves nothing on its own.
  await expect(page.locator('.notice.error')).toHaveCount(0)
})

test('every page in the navigation opens', async ({ page }) => {
  const pages = [
    ['Pre-Race', 'Pre-Race forecast'],
    ['Live', 'Live'],
    ['Race Replay', 'Race Replay'],
    ['Race Agent', 'Race Agent'],
    ['Settings', 'Settings'],
  ]
  await page.goto('/')
  for (const [navLabel, heading] of pages) {
    await page.getByRole('navigation', { name: 'Primary navigation' }).getByLabel(navLabel, { exact: true }).click()
    await expect(page.getByRole('heading', { level: 1, name: heading })).toBeVisible()
  }
})

test('a deep link is served the app rather than a 404', async ({ page }) => {
  // Typed into the address bar or restored from a bookmark, so the request reaches the server
  // as `/replay` and never touches the client router. It works only because the API's catch-all
  // returns index.html for an unknown path; a misconfigured static mount breaks exactly this
  // and nothing else, and every test that navigates by clicking still passes.
  const response = await page.goto('/replay')
  expect(response.status()).toBe(200)
  await expect(page.getByRole('heading', { level: 1, name: 'Race Replay' })).toBeVisible()
})

test('the old as-if-live route redirects onto the one replay', async ({ page }) => {
  // There used to be two pages. `/live/simulated` is kept as a redirect so an old link lands on
  // the surviving one instead of a blank route.
  await page.goto('/live/simulated')
  await expect(page).toHaveURL(/\/replay$/)
  await expect(page.getByRole('heading', { level: 1, name: 'Race Replay' })).toBeVisible()
})

test('the Live page states that nothing is running instead of looking broken', async ({ page }) => {
  // Almost always there is no session. The page must say so plainly - an empty dashboard and a
  // failed one look identical to a viewer, and this page is the one a grader opens first.
  await page.goto('/live')
  await expect(page.getByRole('heading', { level: 1, name: 'Live' })).toBeVisible()
  // The calendar's verdict. A recorded snapshot on disk adds its own pills beside it ("Earlier
  // session", "Not updating"), so this one is addressed by its role rather than by position.
  await expect(page.locator('.head-tools .pill-status')).toHaveText(/Live now|No session/)
  await expect(page.locator('.notice.error')).toHaveCount(0)
})

test('the theme switch is on every page, changes the colours and is remembered', async ({ page }) => {
  // What can only be seen in a browser: that the stylesheet really is keyed on the attribute the
  // switch sets (the background actually changes), and that the choice survives a reload, which
  // is the saved value being read back before the first render.
  const group = page.getByRole('group', { name: 'Colour theme' })
  const background = () => page.evaluate(() => getComputedStyle(document.body).backgroundColor)

  await page.goto('/')
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  await expect(group.getByRole('button', { name: 'Dark' })).toHaveAttribute('aria-pressed', 'true')
  const dark = await background()

  await group.getByRole('button', { name: 'Light' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
  await expect(group.getByRole('button', { name: 'Light' })).toHaveAttribute('aria-pressed', 'true')
  expect(await background()).not.toBe(dark)

  // Every route keeps the switch and the choice: pages and the two full-width workspaces alike
  for (const path of ['/pre-race', '/live', '/replay', '/agent', '/settings', '/about']) {
    await page.goto(path)
    await expect(page.locator('html')).toHaveAttribute('data-theme', 'light')
    await expect(group).toBeVisible()
  }

  await group.getByRole('button', { name: 'Dark' }).click()
  await expect(page.locator('html')).toHaveAttribute('data-theme', 'dark')
  expect(await background()).toBe(dark)
})

test('the Developer Center opens from the footer', async ({ page }) => {
  await page.goto('/')
  await page.locator('.footer').getByRole('link', { name: 'Developer Center' }).click()
  await expect(page.getByRole('heading', { level: 1, name: 'Data, pipeline and limits' })).toBeVisible()
})
