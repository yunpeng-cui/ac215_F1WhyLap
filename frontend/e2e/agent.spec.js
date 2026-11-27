import { test, expect } from './fixtures.js'

// What the page tells the agent about itself.
//
// The gate that keeps this app honest lives in the API's tool layer: it refuses anything past
// `context.lap` for a gated mode. But it refuses it for *the lap the page sent*. Send the lap
// before last and the server gates perfectly against the wrong number; send `mode: "analysis"`
// and it does not gate at all. Either way the server's own tests pass, because the server did
// exactly what it was asked.
//
// So the claim worth testing in a browser is the one no server test can reach: that the context
// leaving the real page matches what the real page is showing. `agentContext.test.js` checks
// the function that builds it; this checks that the page calls it with the lap on screen.
//
// The agent itself is stubbed. Not to avoid a key - to make the assertion deterministic. What is
// being tested is the request, and a real language model would add latency and a sentence that
// varies between runs without adding anything to the thing under test.

const STUB_ANSWER = 'Stubbed answer for the test.'

test('the chat sends the lap the page is showing, under a gated mode', async ({ page }) => {
  const sent = []
  await page.route('**/api/agent/query', async (route) => {
    sent.push(route.request().postDataJSON())
    await route.fulfill({
      status: 200,
      contentType: 'application/json',
      body: JSON.stringify({ answer: STUB_ANSWER, toolCalls: [] }),
    })
  })

  await page.goto('/replay')
  await expect(page.locator('.sim-controls select option').first()).toBeAttached()
  const raceId = await page.locator('.sim-controls select').inputValue()

  // Two laps, so a page that sent a stale lap would send 1 while showing 2 - the off-by-one
  // that a single step cannot distinguish from correct behaviour.
  //
  // Then wait for lap 2's own snapshot to land, not just for the counter to read 2. The
  // context is built from the snapshot the page holds, and the counter advances first: on a CI
  // runner this failed twice with context.lap = 1 while the control bar already said Lap 2.
  // That gap is the safe direction - the agent is told less than the page shows, never more -
  // but asserting across it makes the test depend on a fetch landing between two lines.
  const lapTwoArrived = page.waitForResponse(
    (response) => /\/api\/races\/[^/]+\/laps\/2(\?|$)/.test(response.url()) && response.ok(),
  )
  const nextLap = page.getByRole('button', { name: 'Next lap' })
  await nextLap.click()
  await nextLap.click()
  await expect(page.locator('.sim-controls')).toContainText(/Lap\s*2\b/)
  await lapTwoArrived

  const chat = page.locator('.rail-chat')
  await chat.getByPlaceholder('Ask a question').fill('Who is winning?')
  await chat.getByRole('button', { name: 'Ask' }).click()

  await expect(page.locator('.chat-row.assistant')).toContainText(STUB_ANSWER)

  expect(sent).toHaveLength(1)
  const { context } = sent[0]
  expect(context.lap).toBe(2)
  expect(context.raceId).toBe(raceId)
  // `analysis` is the one ungated mode, for a race openly being studied after the fact. The
  // replay must never claim it: that single string is the difference between an agent that
  // cannot see the end of the race and one that can.
  expect(context.mode).toBe('simulatedLive')
})

test('the agent being unreachable is reported in the chat, not swallowed', async ({ page, browserProblems }) => {
  // The failure a viewer will actually meet - no key configured, quota gone, network down. It
  // must land in the conversation as a visible answer. Logged to the console instead, the chat
  // sits on "Thinking..." for ever and the page looks hung.
  browserProblems.tolerateServerError(/\/api\/agent\/query/)
  await page.route('**/api/agent/query', (route) =>
    route.fulfill({ status: 503, contentType: 'application/json', body: JSON.stringify({ detail: 'agent is not configured' }) }))

  await page.goto('/replay')
  await expect(page.locator('.sim-controls select option').first()).toBeAttached()
  await page.getByRole('button', { name: 'Next lap' }).click()

  const chat = page.locator('.rail-chat')
  await chat.getByPlaceholder('Ask a question').fill('Who is winning?')
  await chat.getByRole('button', { name: 'Ask' }).click()

  await expect(page.locator('.chat-row.assistant.error')).toContainText(/agent is not configured/i)
  await expect(page.locator('.chat-thinking')).toHaveCount(0)
})
