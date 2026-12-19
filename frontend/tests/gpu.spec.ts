import { expect, test } from '@playwright/test'
import type { Job, Summary } from '../src/model'

test.skip(process.env.RML_GPU_E2E !== '1', 'Requires an isolated local CUDA service')

for (const crash of [false, true]) {
  test(
    'single GPU ' + (crash ? 'worker crash and checkpoint recovery' : 'training and telemetry'),
    async ({ page, baseURL }, info) => {
      test.setTimeout(720000)
      expect(['127.0.0.1', 'localhost', '[::1]']).toContain(new URL(baseURL!).hostname)
      const errors: string[] = []
      page.on('pageerror', (e) => errors.push(e.message))
      await page.goto('/training')
      await expect(page.getByText('Service ready')).toBeVisible()
      await expect(
        page.locator('dt').filter({ hasText: 'CUDA devices' }).locator('+ dd'),
      ).toHaveText(/^[1-9]\d*$/)
      await page.getByText('CPU demonstration', { exact: true }).first().click()
      await page.getByText('Quick run', { exact: true }).last().click()
      await page.getByText('CPU', { exact: true }).first().click()
      await page.getByText('CUDA', { exact: true }).last().click()
      await expect(page.getByText('Single process without DDP')).toBeVisible()
      await page.getByRole('button', { name: 'Launch training' }).click()
      await expect(page).toHaveURL(/jobs\/[a-f0-9]{32}$/)
      const api = '/api/v1' + new URL(page.url()).pathname
      const job = async (): Promise<Job> => (await page.request.get(api)).json()
      const tab = (name: string) =>
        page
          .getByRole('navigation', { name: 'Experiment sections' })
          .getByRole('link', { name, exact: true })
          .click()
      try {
        expect((await job()).config).toEqual({ profile: 'quick', device: 'cuda', world_size: 1 })
        await expect(page.locator('.metadata')).toContainText('CUDA / 1 worker')
        if (crash) {
          // Use the first periodic checkpoint. A quick GPU job can finish in seconds.
          await tab('Faults')
          await page.getByRole('button', { name: 'Review fault' }).click({ timeout: 90000 })
          await page.getByRole('button', { name: 'Inject fault', exact: true }).click()
          await expect(page.getByText(/Accepted for processing/)).toBeVisible()
        } else {
          await expect(page.locator('.stats output').first()).toHaveText(/^[1-9]/, {
            timeout: 90000,
          })
          await page.screenshot({ path: info.outputPath('monitor.png'), fullPage: true })
        }
        await expect(page.getByText('Recorded', { exact: true })).toBeVisible({ timeout: 630000 })
        const result = await job()
        expect(result.state, result.reason ?? undefined).toBe('COMPLETED')
        expect(result.global_step).toBe(300)
        const summary: Summary = await (await page.request.get(api + '/summary')).json()
        expect(summary.training_tokens_per_second).toBeGreaterThan(0)
        expect(summary.recoveries?.length ?? 0).toBe(crash ? 1 : 0)
        if (crash) {
          expect(summary.recoveries?.[0].success).toBe(true)
          await tab('Recovery')
          await expect(page.getByText(/Generation 1 \/ Recovered/)).toBeVisible()
          await page.screenshot({ path: info.outputPath('recovery.png'), fullPage: true })
        }
        await tab('Workers')
        await expect(page.locator('.worker')).toHaveCount(1)
        // CUDA allocator data arrives through the actual WebSocket. NVML is optional.
        await expect(
          page.locator('dt').filter({ hasText: 'Allocated memory' }).locator('+ dd'),
        ).toHaveText(/^[1-9].*iB$/)
        await page.screenshot({ path: info.outputPath('workers.png'), fullPage: true })
        await tab('Checkpoints')
        await expect(page.locator('tbody').getByText('300', { exact: true }).first()).toBeVisible()
        await tab('Monitor')
        await expect(page.locator('.recharts-line-curve').first()).toBeVisible()
        await expect(page.locator('.stats output').first()).toHaveText('300')
        expect(errors).toEqual([])
      } finally {
        if (['QUEUED', 'STARTING', 'RUNNING', 'RECOVERING'].includes((await job()).state))
          await page.request.post(api + '/stop')
      }
    },
  )
}
