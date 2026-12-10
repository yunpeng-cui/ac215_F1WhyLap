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
  //
  // "Two laps" is the race's second scored lap, read from its manifest: a race whose source data
  // has no lap 1 (2026 Abu Dhabi) steps from the grid to lap 2 and then to lap 3.
  const manifest = await page.request.get(`/api/races/${raceId}/laps?model_id=inrace-condlogit-f0f1-v0.4`)
  expect(manifest.ok()).toBeTruthy()
  const second = (await manifest.json()).availableLaps[1]
  const lapTwoArrived = page.waitForResponse(
    (response) => new RegExp(`/api/races/[^/]+/laps/${second}(\\?|$)`).test(response.url()) && response.ok(),
  )
  const nextLap = page.getByRole('button', { name: 'Next lap' })
  await nextLap.click()
  await nextLap.click()
  await expect(page.locator('.sim-controls')).toContainText(new RegExp(`Lap\\s*${second}\\b`))
  await lapTwoArrived
  // One model's response is not the snapshot: the page joins all three before the chat's context
  // moves. Wait for the lap the chat will actually send, which the panel exposes.
  await expect(page.locator(`.rail-chat[data-lap="${second}"]`)).toBeAttached()

  const QUESTION = 'Who is winning?'
  const chat = page.locator('.rail-chat')
  await chat.getByPlaceholder('Ask a question').fill(QUESTION)
  await chat.getByRole('button', { name: 'Ask' }).click()

  await expect(page.locator('.chat-row.assistant')).toContainText(STUB_ANSWER)

  // The chat is not the only caller of this endpoint: the commentary feed asks it too, on its
  // own schedule, and the stub above catches both. On a runner the feed's request arrived first
  // and sent[0] was its, not the chat's - which is also why the first version of this test read
  // lap 1. Pick ours out by the question rather than by arrival order.
  const mine = sent.filter((request) => request.question === QUESTION)
  expect(mine, 'exactly one request carried the typed question').toHaveLength(1)

  const { context } = mine[0]
  expect(context.lap).toBe(second)
  expect(context.raceId).toBe(raceId)
  // `analysis` is the one ungated mode, for a race openly being studied after the fact. The
  // replay must never claim it: that single string is the difference between an agent that
  // cannot see the end of the race and one that can.
  expect(context.mode).toBe('simulatedLive')

  // Both callers share this endpoint, so both must be gated alike. A feed asking under
  // `analysis`, or for a lap past the playhead, would be the way to obtain exactly what the
  // chat is refused - which is what RaceChat's own comment says must never be possible. Worth
  // asserting now that CI has shown the feed's requests land in the middle of this test.
  for (const request of sent) {
    expect(request.context.mode, `mode on: ${request.question.slice(0, 40)}`).toBe('simulatedLive')
    expect(request.context.lap, `lap on: ${request.question.slice(0, 40)}`).toBeLessThanOrEqual(second)
  }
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
