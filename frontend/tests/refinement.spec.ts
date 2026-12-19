import { test, expect } from '@playwright/test'

test('component paths support hover, keyboard selection and the recovery sequence', async ({
  page,
}) => {
  await page.goto('/architecture')
  await expect(page.locator('.board svg path').first()).toBeAttached()
  const details = page.locator('#component-detail')
  await page.getByRole('button', { name: 'Durable command spool' }).hover()
  await expect(details).toContainText('Rank 0 claims')
  const service = page.getByRole('button', { name: 'FastAPI service' })
  await service.focus()
  await page.keyboard.press('Enter')
  await expect(service).toHaveAttribute('aria-pressed', 'true')
  await expect(details).toContainText('SQLite')
  await page.getByRole('button', { name: /Group restarts/ }).click()
  await expect(details).toContainText('elastic agent')
  await expect(page.locator('.board .hi').first()).toBeAttached()
})

test('delayed history, connection loss, retry, filters and no matching runs', async ({ page }) => {
  let release!: () => void
  const hold = new Promise<void>((resolve) => {
    release = resolve
  })
  await page.route(
    '**/api/v1/jobs?*',
    async (route) => {
      await hold
      await route.abort()
    },
    { times: 1 },
  )
  await page.goto('/history')
  await expect(page.getByText('Loading experiments…')).toBeVisible()
  release()
  await expect(page.getByText(/Experiment history is unavailable/)).toBeVisible()
  await expect(page.getByText(/No retained experiments/)).toHaveCount(0)
  await page.getByRole('button', { name: 'Retry' }).click()
  await expect(page.getByText(/of \d+ runs/)).toBeVisible()
  await page.getByRole('combobox', { name: 'Workload' }).selectOption('cpu_demo')
  await page.getByRole('combobox', { name: 'Device' }).selectOption('cuda')
  await page.getByRole('combobox', { name: 'State' }).selectOption('COMPLETED')
  await expect(page).toHaveURL(/state=COMPLETED/)
  await expect(page.locator('tbody tr')).toHaveCount(0)
  await page.getByText('Clear filters').click()
  await expect(page).toHaveURL(/\/history$/)
})

test('a real deadline failure on an empty disposable service', async ({ page, baseURL }) => {
  test.skip(
    process.env.RML_DEADLINE_E2E !== '1',
    'Requires a fresh disposable API with RML_RUNTIME=1',
  )
  expect(['127.0.0.1', 'localhost', '[::1]']).toContain(new URL(baseURL!).hostname)
  expect((await (await page.request.get('/api/v1/system/resources')).json()).runtime_seconds).toBe(
    1,
  )
  await page.goto('/history')
  await expect(page.getByText(/No retained experiments/)).toBeVisible()
  await page.getByText('Start a guided demo').click()
  await page.getByRole('button', { name: 'Launch training' }).click()
  await expect(page.locator('.runheader')).toContainText('Failed', { timeout: 60000 })
  await expect(page.getByText('Runtime exceeded')).toBeVisible()
  await expect(page.getByText('No rank 0 samples recorded.')).toBeVisible()
  await expect(page.getByText('Stop training', { exact: true })).toHaveCount(0)
})

test('guided run follows real metrics, an injected failure, restore and resumed updates', async ({
  page,
  baseURL,
}, info) => {
  test.skip(
    process.env.RML_GUIDE_E2E !== '1',
    'Requires an isolated local service with two CPU workers',
  )
  test.setTimeout(180000)
  expect(['127.0.0.1', 'localhost', '[::1]']).toContain(new URL(baseURL!).hostname)
  await page.goto('/')
  await page.getByRole('link', { name: 'Guided demo' }).click()
  const guide = page.locator('.guide')
  await expect(guide).toContainText('1 / 5')
  await page.getByRole('button', { name: 'Launch training' }).click()
  await expect(page).toHaveURL(/jobs\/[0-9a-f]{32}\?guide=1$/)
  const job = '/api/v1' + new URL(page.url()).pathname
  try {
    await expect(guide).toContainText('2 / 5')
    await expect(page.locator('.runheader')).toContainText('Running', { timeout: 60000 })
    await expect(page.locator('.stats output').first()).toHaveText(/^[1-9]/, { timeout: 60000 })
    await expect(guide).toContainText('3 / 5', { timeout: 60000 })
    await page.screenshot({ path: info.outputPath('guide.png'), fullPage: true })
    await guide.getByText('View checkpoints').click()
    await expect(page.locator('tbody tr').first()).toBeVisible()
    await guide.getByText('Choose worker failure').click()
    await page.getByRole('button', { name: 'Review fault' }).click()
    await page.getByRole('button', { name: 'Inject fault', exact: true }).click()
    await expect(page).toHaveURL(/recovery\?guide=1$/)
    await expect(guide).toContainText('4 / 5')
    await expect(page.locator('.runheader')).toContainText('Recovering')
    await expect(guide).toContainText(/Restored step \d+.*resumed at step \d+/, { timeout: 60000 })
    await expect(page.locator('.runheader')).toContainText('Running')
    await page.screenshot({ path: info.outputPath('resume.png'), fullPage: true })
    await guide.getByText('Watch resumed training').click()
    await expect(page.locator('.recharts-line-curve').first()).toBeVisible()
    await guide.getByText('Exit guide').click()
    await expect(guide).toHaveCount(0)
    await page.getByRole('button', { name: 'Stop training' }).click()
    await page.getByRole('button', { name: 'Stop group' }).click()
    await expect(page.locator('.runheader')).toContainText('Stopped', { timeout: 60000 })
    await page.getByRole('navigation', { name: 'Primary' }).getByText('History').click()
    await page.getByRole('combobox', { name: 'State' }).selectOption('STOPPED')
    const row = page.locator('tbody tr').filter({ hasText: job.split('/').at(-1)!.slice(0, 8) })
    await expect(row.locator('td').nth(7)).toHaveText('1')
    await expect(row.locator('td').nth(8)).toHaveText(/^\d+\.\d{3} s$/)
  } finally {
    const state = (await (await page.request.get(job)).json()).state
    if (['QUEUED', 'RUNNING', 'STARTING', 'RECOVERING'].includes(state))
      await page.request.post(job + '/stop')
  }
})
