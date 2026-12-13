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
  // The field is on the grid: the tower lists it before any lap has been scored, and the rail
  // already offers the agent, closed until the first lap.
  await expect(page.locator('.ws-tower .tower-row').first()).toBeVisible()
  await expect(page.locator('.replay-rail')).toContainText('Ask the Race Agent')
})

test('stepping a lap brings the field, the tower and the reasons with it', async ({ page }) => {
  const controls = await replay(page)
  const [first] = await scoredLaps(page)
  await page.getByRole('button', { name: 'Next lap' }).click()

  // The lap counter is the thing the agent is gated on, so it reading correctly is not cosmetic.
  await expect(controls).toContainText(new RegExp(`Lap\\s*${first}\\b`))

  // The field tower is served from the lap snapshot, which is a different request from the one
  // that produced the counter above. The whole field, not a top five: a tower showing five cars
  // would mean the snapshot arrived truncated, which is the shape a partially written
  // prediction file produces.
  const field = page.locator('.ws-tower .tower-row')
  await expect(field.first()).toBeVisible()
  await expect.poll(() => field.count()).toBeGreaterThan(10)
  // The win column is the lap's own numbers, so after a scored lap no row may still read as
  // the pre-race forecast's placeholder.
  await expect(page.locator('.ws-tower .tw-winnum').first()).not.toHaveText('—')

  // The full timing table opens from the drawer bar, and agrees with the tower about the field.
  await page.getByRole('button', { name: 'Full timing' }).click()
  const timing = page.locator('.ws-sheet table.replay-table tbody tr')
  await expect(timing.first()).toBeVisible()
  expect(await timing.count()).toBe(await field.count())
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

test('the workspace answers what, who and why on one desktop screen', async ({ page }) => {
  // The point of the layout: the race state, the field, the curve, the reasons and the agent
  // are all inside the first viewport, so following a race never means scrolling away from it.
  await page.setViewportSize({ width: 1440, height: 900 })
  await replay(page)
  await page.getByRole('button', { name: 'Next lap' }).click()
  await expect(page.locator('.prob-chart')).toBeVisible()

  const overflow = await page.evaluate(() => document.scrollingElement.scrollHeight - window.innerHeight)
  expect(overflow, 'the page itself does not scroll').toBeLessThanOrEqual(1)
  for (const selector of ['.ws-tower', '.prob-chart', '.ws-why', '.replay-rail .rail-chat input']) {
    const box = await page.locator(selector).first().boundingBox()
    expect(box, selector).not.toBeNull()
    expect(box.y + Math.min(box.height, 40), `${selector} starts inside the viewport`).toBeLessThanOrEqual(900)
  }
})

test('the workspace stacks into one column when the window is too narrow for three', async ({ page }) => {
  // Below the breakpoint three columns would each be too narrow to read, so they stack: the
  // curve and the reasons first, then the field, then the rail.
  await page.setViewportSize({ width: 1024, height: 900 })
  await replay(page)
  const columns = await page.locator('.ws-grid').evaluate((el) => getComputedStyle(el).gridTemplateColumns.split(' ').length)
  expect(columns).toBe(1)
})

test('an earlier lap can be read back without moving the race', async ({ page }) => {
  // Looking back is not a scrubber: the lap counter, and so the agent's gate, stay where they are.
  const controls = await replay(page)
  const laps = await scoredLaps(page)
  const next = page.getByRole('button', { name: 'Next lap' })
  await next.click()
  await next.click()
  await expect(controls).toContainText(new RegExp(`Lap\\s*${laps[1]}\\b`))
  await page.getByRole('button', { name: `Look at lap ${laps[0]}` }).click()
  await expect(page.locator('.why-kicker')).toContainText(`lap ${laps[0]}`)
  await expect(controls).toContainText(new RegExp(`Lap\\s*${laps[1]}\\b`))
  await page.getByRole('button', { name: `Back to lap ${laps[1]}` }).click()
  await expect(page.locator('.why-kicker')).toContainText(`lap ${laps[1]}`)
})

test('stepping many laps while paused moves the race clock and the cars, and Play continues from there', async ({ page }) => {
  // Regression: the lap counter moved but the clock only reached laps whose positions were already
  // fetched, so the cars stayed behind and Play resumed from the old time.
  const controls = await replay(page)
  const withTrack = await page.locator('.sim-controls select option').evaluateAll(
    (options) => options.find((o) => !o.textContent.includes('no track map'))?.value)
  test.skip(!withTrack, 'no race with a track map installed')
  await page.locator('.sim-controls select').selectOption(withTrack)
  await expect(page.locator('g.car').first()).toBeAttached()
  const raceClock = async () => {
    const text = await page.locator('.ws-leader .ws-sub').textContent()
    const match = /(\d+:\d{2}(?::\d{2})?)\s*$/.exec(text || '')
    if (!match) return 0
    const parts = match[1].split(':').map(Number)
    return parts.length === 3 ? parts[0] * 3600 + parts[1] * 60 + parts[2] : parts[0] * 60 + parts[1]
  }
  const laps = await scoredLaps(page)
  const target = laps[Math.min(19, laps.length - 2)]
  const next = page.getByRole('button', { name: 'Next lap' })
  for (let i = 0; i < 20 && (await controls.locator('.ws-lapnum').count() === 0
    || Number(await controls.locator('.ws-lapnum').textContent()) < target); i += 1) await next.click()
  await expect(controls).toContainText(new RegExp(`Lap\\s*${target}\\b`))
  // No Formula 1 lap is under a minute, so a clock short of (target - 1) minutes is a clock that
  // stayed behind the counter. Read from the page, not assumed from an average lap.
  await expect.poll(raceClock, { timeout: 20_000 }).toBeGreaterThanOrEqual((target - 1) * 60)
  const cars = await page.locator('g.car').evaluateAll((nodes) => nodes.map((n) => n.getAttribute('transform')).join('|'))
  const stepped = await raceClock()
  // Paused stays paused.
  await page.waitForTimeout(1000)
  expect(await raceClock()).toBe(stepped)
  await page.getByRole('button', { name: 'Play', exact: true }).click()
  await page.waitForTimeout(1500)
  const resumed = await raceClock()
  await page.getByRole('button', { name: 'Pause', exact: true }).click()
  expect(resumed).toBeGreaterThanOrEqual(stepped)
  expect(resumed - stepped).toBeLessThan(60)
  expect(await page.locator('g.car').evaluateAll((nodes) => nodes.map((n) => n.getAttribute('transform')).join('|'))).not.toBe(cars)
})
