import test from 'node:test'
import assert from 'node:assert/strict'
import { historyStats } from '../src/historyStats.ts'
import type { Summary } from '../src/model.ts'

test('only completed jobs use the actual final step as a confirmed total', () => {
  const job = { state: 'RUNNING' as const, global_step: 120 }
  assert.equal(historyStats(job, undefined, 300).provisional, true)
  assert.equal(historyStats(job, undefined, 100).total, null)
  assert.equal(historyStats(job, undefined, null).total, null)
  assert.equal(historyStats({ ...job, state: 'COMPLETED' }, undefined, 300).total, 120)
  assert.equal(historyStats({ ...job, state: 'FAILED' }, undefined, 300).total, 300)
  assert.equal(historyStats(job, undefined, 300).count, undefined)
  assert.equal(historyStats(job, undefined, 300).latency, undefined)
})
test('recovery counts exclude failed attempts and preserve zero duration', () => {
  const job = { state: 'COMPLETED' as const, global_step: 42 }
  const attempt = {
    generation: 1,
    restored_step: 20,
    lost_steps: 1,
    recomputed_steps: 1,
    success: true,
    recovery_seconds: 0,
  }
  const summary: Summary = {
    state: 'COMPLETED',
    lost_steps: 1,
    recomputed_steps: 1,
    runtime_seconds: 6,
    recoveries: [attempt, { ...attempt, generation: 2, success: false, recovery_seconds: null }],
  }
  const stats = historyStats(job, summary, 300)
  assert.equal(stats.count, 1)
  assert.equal(stats.latency, 0)
  assert.equal(stats.runtime, 6)
  assert.equal(historyStats(job, { ...summary, recoveries: [] }, 300).count, 0)
})
