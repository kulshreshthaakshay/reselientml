import test from 'node:test'
import assert from 'node:assert/strict'
import { applyFrame, emptyFeed, snapshot } from '../src/feed.ts'
import { eligible, latestUtilization } from '../src/model.ts'

const id = 'a'.repeat(32)
const timestamp = new Date(0).toISOString()
const msg = (type: string, sequence: number, payload: object) => ({
  type,
  sequence,
  payload,
  timestamp,
  job_id: id,
  version: 1,
})
const job = {
  id,
  config: { profile: 'quick', device: 'cpu', world_size: 2 },
  created: timestamp,
  started: timestamp,
  finished: null,
  exit_code: null,
  reason: null,
  artifact_dir: 'runs/' + id,
  state: 'RUNNING',
  generation: 1,
  global_step: 5,
}
const metric = {
  rank: 0,
  global_step: 5,
  generation: 0,
  timestamp,
  loss: 1,
  lr: 0.001,
  tokens_per_second: 1,
  step_seconds: 1,
  worker_state: 'TRAINING',
}

test('sparse GPU readings preserve zero utilization and never cross a restart', () => {
  const feed = emptyFeed()
  const sample = { ...metric, allocated_bytes: 1024, utilization_percent: 0 }
  applyFrame(feed, id, msg('METRIC', 1, sample))
  applyFrame(feed, id, msg('METRIC', 2, { ...metric, global_step: 6 }))
  assert.deepEqual(latestUtilization(feed.metrics[0], 0), sample)
  assert.equal(latestUtilization(feed.metrics[0], 1), undefined)
  applyFrame(feed, id, msg('METRIC', 3, { ...metric, generation: 1 }))
  assert.equal(latestUtilization(feed.metrics[0], 1), undefined)
  assert.equal(latestUtilization([], 0), undefined)
})

test('control messages reuse the cursor and replay preserves repeated steps', () => {
  const feed = emptyFeed()
  const accept = (type: string, n: number, payload: object) =>
    applyFrame(feed, id, msg(type, n, payload))
  accept('SNAPSHOT', 0, { job, workers: [], latest: 2 })
  assert.equal(feed.cursor, 0)
  accept('METRIC', 1, metric)
  const prior = snapshot(feed)
  accept('METRIC', 1, metric)
  accept('HEARTBEAT', 1, { job, workers: [] })
  accept('SNAPSHOT', 1, { job, workers: [], latest: 2 })
  accept('METRIC', 2, { ...metric, generation: 1 })
  accept('TERMINAL', 2, { job: { ...job, state: 'COMPLETED' } })
  assert.deepEqual(
    feed.metrics[0].map((x) => x.generation),
    [0, 1],
  )
  assert.equal(prior.metrics[0].length, 1)
  assert.equal(feed.terminal, true)
})
test('malformed frames, foreign jobs and gaps never advance the cursor', () => {
  const feed = emptyFeed()
  const sample = msg('METRIC', 1, metric)
  for (const m of [
    msg('METRIC', 2, metric),
    { ...sample, version: 2 },
    { ...sample, job_id: 'x' },
    msg('METRIC', 1, {}),
    msg('TERMINAL', 1, { job }),
  ]) {
    assert.throws(() => applyFrame(feed, id, m))
    assert.equal(feed.cursor, 0)
  }
})
test('events and metrics share one bounded ordered feed', () => {
  const feed = emptyFeed()
  for (let i = 1; i <= 2001; i++)
    applyFrame(feed, id, msg('METRIC', i, { ...metric, global_step: i }))
  for (let i = 1; i <= 501; i++)
    applyFrame(
      feed,
      id,
      msg('EVENT', 2001 + i, {
        ...metric,
        event_id: String(i),
        event_type: 'EVENT',
        severity: 'INFO',
        message: '',
        metadata: {},
      }),
    )
  assert.equal(feed.metrics[0].length, 2000)
  assert.equal(feed.events.length, 500)
  assert.equal(feed.events[0].event_id, '2')
  assert.equal(feed.cursor, 2502)
})
test('checkpoint requirements match command admission', () => {
  assert.equal(eligible('straggler', 0), '')
  assert.ok(eligible('worker_crash', 0))
  assert.ok(eligible('checkpoint_interruption', 0))
  assert.ok(eligible('nan_loss', 0))
  assert.ok(eligible('checkpoint_corruption', 1))
  assert.equal(eligible('checkpoint_corruption', 2), '')
})

test('a partial replay cannot finish or replace valid state with a malformed snapshot', () => {
  const feed = emptyFeed()
  applyFrame(feed, id, msg('SNAPSHOT', 0, { job, workers: [], latest: 2 }))
  applyFrame(feed, id, msg('METRIC', 1, metric))
  const prior = snapshot(feed)
  for (const frame of [
    msg('TERMINAL', 1, { job: { ...job, state: 'COMPLETED' } }),
    msg('SNAPSHOT', 1, { job: { ...job, state: 'STOPPING' }, workers: [], latest: 0 }),
    msg('HEARTBEAT', 1, { job: { ...job, config: null }, workers: [] }),
  ]) {
    assert.throws(() => applyFrame(feed, id, frame))
    assert.deepEqual(feed, prior)
  }
})

test('the guide requires the next rank-zero generation and retains the recovery across event rotation', () => {
  const feed = emptyFeed()
  let seq = 0
  const record = (event_type: string, generation: number, rank = 0) =>
    applyFrame(
      feed,
      id,
      msg(event_type, ++seq, {
        ...metric,
        generation,
        rank,
        event_id: String(seq),
        severity: 'INFO',
        event_type,
        metadata: {},
        message: event_type === 'FAULT_INJECTED' ? 'worker_crash' : '',
      }),
    )
  record('FAULT_INJECTED', 0)
  record('CHECKPOINT_RESTORED', 0)
  record('RECOVERY_COMPLETED', 1, 1)
  assert.equal(snapshot(feed).demo.restore, undefined)
  assert.equal(snapshot(feed).demo.resume, undefined)
  const before = snapshot(feed)
  record('CHECKPOINT_RESTORED', 1)
  record('RECOVERY_COMPLETED', 1)
  for (let i = 0; i < 502; i++) record('TRAINING_STEP_COMPLETED', 1)
  assert.equal(before.demo.restore, undefined)
  assert.equal(feed.demo.restore?.generation, 1)
  assert.equal(feed.demo.resume?.generation, 1)
  record('FAULT_INJECTED', 1)
  assert.equal(snapshot(feed).demo.resume, undefined)
})
