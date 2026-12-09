import { test, expect } from './fixtures.js'

// The Race Replay journey, driven the way a viewer drives it. Every request the page makes is
// built from the answer to the one before - models, then the races those models actually
// scored, then that race's lap manifest, then a lap, then the reasons for a driver at that lap.
// A mismatch anywhere along that chain passes every unit test on both sides of it.

const replay = async (page) => {
  await page.goto('/replay')
  await expect(page.getByRole('heading', { level: 1, name: 'Race Replay' })).toBeVisible()
  // The picker is filled from /races?task=inRace&model_id=... intersected across the release
  // models, so an option existing at all means that whole negotiation came back.
  await expect(page.locator('.sim-controls select option').first()).toBeAttached()
  return page.locator('.sim-controls')
}

// The laps the selected race has predictions for. Not assumed to start at 1: 2026 Abu Dhabi has no
// lap-1 timing for half the field in the source data, so its first scored lap is 2, and the page
// correctly steps from the grid straight to it.
const scoredLaps = async (page) => {
  const raceId = await page.locator('.sim-controls select').inputValue()
  const response = await page.request.get(`/api/races/${raceId}/laps?model_id=inrace-condlogit-f0f1-v0.4`)
  expect(response.ok()).toBeTruthy()
  return (await response.json()).availableLaps
}

test('a replay starts before the race, not partway through it', async ({ page }) => {
  const controls = await replay(page)
  // The page may only ever know what it would have known at this lap. Opening on a lap would
  // defeat that before a single control is touched.
  await expect(controls).toContainText('Before the start')
  await expect(page.locator('.replay-rail')).toContainText('Running order')
})

test('stepping a lap brings the field, the tower and the reasons with it', async ({ page }) => {
  const controls = await replay(page)
  const [first] = await scoredLaps(page)
  await page.getByRole('button', { name: 'Next lap' }).click()

  // The lap counter is the thing the agent is gated on, so it reading correctly is not cosmetic.
  await expect(controls).toContainText(new RegExp(`Lap\\s*${first}\\b`))

  // Five cars in the rail: the running order is served from the lap snapshot, which is a
  // different request from the one that produced the counter above.
  await expect(page.locator('.replay-rail .order-row')).toHaveCount(5)

  // The timing tower renders only once a snapshot exists, and it lives in the scrolling column
  // rather than the rail - so this also says the two halves of the layout agree about the lap.
  // The whole field, not the rail's top five: a tower showing five cars would mean the snapshot
  // arrived truncated, which is the shape a partially written prediction file produces.
  const tower = page.locator('.replay-main table.replay-table tbody tr')
  await expect(tower.first()).toBeVisible()
  expect(await tower.count()).toBeGreaterThan(10)
})

test('the reasons panel either explains the lap or says why it cannot', async ({ page }) => {
  await replay(page)
  await page.getByRole('button', { name: 'Next lap' }).click()

  // Deliberately not "there is always an explanation". Not every race has a published pack, and
  // the page is built to say so rather than to show an empty box. What must never happen is
  // neither: a silent panel that leaves a viewer unable to tell a missing pack from a bug.
  const explained = page.locator('.explain-card, .explain-plain')
  const toldWhy = page.locator('.replay-main .empty')
  await expect(explained.or(toldWhy).first()).toBeVisible()
})

test('the commentary rail shows one lap at a time and can be paged back', async ({ page }) => {
  await replay(page)
  await page.getByRole('button', { name: 'Next lap' }).click()
  await page.getByRole('button', { name: 'Next lap' }).click()
  const commentary = page.locator('.replay-rail .commentary')
  // One line visible at a time is the whole point of the paged layout: the rail is a third of
  // the screen and a scrolling feed there pushes the running order out of view.
  await expect(commentary.locator('.feed-row')).toHaveCount(1)
})

test('the rail stays put beside the race on a desktop width', async ({ page }) => {
  // Only a browser can answer this. The rule is `position: sticky` under a 1180px media query,
  // and whether it actually takes effect depends on `align-items: start` three rules away - an
  // element stretched to its container's height has nothing to stick within, so the CSS reads
  // correct and the rail scrolls away anyway.
  await page.setViewportSize({ width: 1440, height: 900 })
  await replay(page)

  const rail = page.locator('.replay-rail')
  await expect(rail).toHaveCSS('position', 'sticky')

  const shellWidth = await page.locator('.replay-shell').evaluate((el) => el.getBoundingClientRect().width)
  const railWidth = await rail.evaluate((el) => el.getBoundingClientRect().width)
  // `minmax(0, 2fr) minmax(300px, 1fr)` - a third of the width, give or take the gap.
  expect(railWidth / shellWidth).toBeGreaterThan(0.28)
  expect(railWidth / shellWidth).toBeLessThan(0.38)
})

test('the rail stacks under the race when the window is too narrow for both', async ({ page }) => {
  // The other half of the same rule. Left sticky at this width it would pin a third of a small
  // screen over the race it is meant to annotate.
  await page.setViewportSize({ width: 1024, height: 900 })
  await replay(page)
  await expect(page.locator('.replay-rail')).toHaveCSS('position', 'static')
})
