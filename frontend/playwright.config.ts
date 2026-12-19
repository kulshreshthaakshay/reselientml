import { defineConfig } from '@playwright/test'
export default defineConfig({
  testDir: 'tests',
  testMatch: '*.spec.ts',
  workers: 1,
  timeout: 120000,
  expect: { timeout: 15000 },
  use: {
    baseURL: process.env.CONSOLE_URL ?? 'http://127.0.0.1:5173',
    trace: 'off',
    viewport: { width: 1280, height: 800 },
  },
})
