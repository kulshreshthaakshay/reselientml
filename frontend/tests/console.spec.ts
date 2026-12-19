import { test, expect } from '@playwright/test'

test('navigation, worker illustration and responsive shell', async ({ page }, info) => {
  const errors: string[] = []
  page.on('pageerror', (err) => errors.push(err.message))
  await page.goto('/')
  await expect(
    page.getByRole('heading', { name: /Distributed training\. Engineered for failure\./ }),
  ).toBeVisible()
  await expect(page.getByText('Service ready')).toBeVisible()
  await page.screenshot({ path: info.outputPath('landing.png'), fullPage: true })
  await page.getByRole('button', { name: 'Rank 1' }).focus()
  await expect(page.getByText('Rank 1 contributes its worker state')).toBeVisible()
  for (const width of [390, 768, 1280, 1920]) {
    await page.setViewportSize({ width, height: 850 })
    for (const path of ['/', '/training', '/history', '/architecture']) {
      await page.goto(path)
      await expect(page.locator('main h1')).toBeVisible()
      await expect(page.getByText('Service ready')).toBeVisible()
      expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true)
      if (width === 390 || width === 1280)
        await page.screenshot({
          path: info.outputPath((path.slice(1) || 'home') + width + '.png'),
          fullPage: true,
        })
    }
  }
  expect(errors).toEqual([])
})

test('two-rank crash, restore, replay and history', async ({ page }, info) => {
  test.skip(process.env.RML_E2E !== '1', 'Requires an isolated local training service')
  test.setTimeout(720000)
  const host = new URL(process.env.CONSOLE_URL ?? 'http://127.0.0.1:5173').hostname
  expect(['127.0.0.1', 'localhost', '[::1]']).toContain(host)
  const errors: string[] = []
  page.on('pageerror', (err) => errors.push(err.message))
  await page.goto('/training')
  if (process.env.RML_COMPLETE === '1') {
    await page.getByText('CPU demonstration', { exact: true }).first().click()
    await page.getByText('Quick run', { exact: true }).last().click()
  }
  await page.getByRole('button', { name: 'Launch training' }).click()
  await expect(page).toHaveURL(/jobs\/[a-f0-9]{32}$/)
  const url = page.url()
  const path = new URL(url).pathname
  const run = () => page.request.get('/api/v1' + path).then((r) => r.json())
  try {
    await expect(page.getByText('Running', { exact: true })).toBeVisible({ timeout: 60000 })
    await page.getByRole('button', { name: 'Request checkpoint' }).click()
    await expect(page.getByText(/Checkpoint requested/)).toBeVisible()
    await page.getByRole('link', { name: 'Workers' }).click()
    await expect(page.locator('.worker')).toHaveCount(2)
    await page.getByRole('link', { name: 'Checkpoints', exact: true }).click()
    await expect(page.locator('tbody tr').first()).toBeVisible()
    await page.getByRole('link', { name: 'Faults' }).click()
    await page.getByRole('button', { name: 'Review fault' }).click()
    await page.getByRole('button', { name: 'Inject fault', exact: true }).click()
    await expect(page.getByText(/Accepted for processing/)).toBeVisible()
    await page.getByRole('link', { name: 'Recovery', exact: true }).click()
    await expect(page.getByText('Recovery completed', { exact: true }).first()).toBeVisible({
      timeout: 60000,
    })
    await page.goto(url)
    await expect(page.locator('.recharts-line-curve').first()).toBeVisible()
    await page.screenshot({ path: info.outputPath('live.png'), fullPage: true })
    if (process.env.RML_COMPLETE !== '1') {
      await page.getByRole('button', { name: 'Stop training' }).click()
      await page.getByRole('button', { name: 'Stop group' }).click()
    }
    const state = process.env.RML_COMPLETE === '1' ? 'COMPLETED' : 'STOPPED'
    await expect.poll(async () => (await run()).state, { timeout: 640000 }).toBe(state)
    await expect(page.getByText('Recorded', { exact: true })).toBeVisible()
    await page.getByRole('link', { name: 'Recovery', exact: true }).click()
    await expect(page.getByText(/Generation 1 \/ Recovered/)).toBeVisible()
    await page.screenshot({ path: info.outputPath('recovery.png'), fullPage: true })
    await page.getByRole('navigation', { name: 'Primary' }).getByText('History').click()
    await expect(page.getByRole('heading', { name: 'Experiment history' })).toBeVisible()
    // Interrupt a real replay once. Every frame comes from the service.
    const cursors: string[] = []
    await page.routeWebSocket('**/ws/v1/jobs/**', (client) => {
      cursors.push(new URL(client.url()).searchParams.get('after') ?? '')
      const server = client.connectToServer()
      if (cursors.length !== 1) return
      let cut = false
      server.onMessage((message) => {
        if (cut) return
        if (JSON.parse(message.toString()).sequence > 2) {
          cut = true
          void client.close({ code: 4001, reason: 'Test disconnect' })
          void server.close()
        } else client.send(message)
      })
    })
    await page.getByRole('link', { name: path.split('/').at(-1)!.slice(0, 8) }).click()
    await expect(page.getByText('Recorded', { exact: true })).toBeVisible()
    expect(cursors).toEqual(['0', '2'])
    await page.setViewportSize({ width: 390, height: 850 })
    for (const name of ['Workers', 'Faults', 'Checkpoints', 'Recovery', 'Monitor']) {
      await page
        .getByRole('navigation', { name: 'Experiment sections' })
        .getByRole('link', { name })
        .click()
      await expect(page.locator('main h2').first()).toBeVisible()
      expect(await page.evaluate(() => document.body.scrollWidth <= innerWidth)).toBe(true)
    }
    expect(errors).toEqual([])
  } finally {
    if (['RUNNING', 'STARTING', 'RECOVERING'].includes((await run()).state))
      await page.request.post('/api/v1' + path + '/stop')
  }
})
