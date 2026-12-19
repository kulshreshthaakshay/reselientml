import { z } from 'zod'
import { finished, type Worker, type Metric, type Job, type LogEvent } from './model.ts'

const envelope = z.object({
  version: z.literal(1),
  job_id: z.string(),
  type: z.string(),
  sequence: z.int().nonnegative(),
  timestamp: z.string(),
  payload: z.record(z.string(), z.unknown()),
})
const base = z.object({
  rank: z.int(),
  global_step: z.int(),
  generation: z.int(),
  timestamp: z.string(),
})
const metric = base
  .extend({
    loss: z.number(),
    lr: z.number(),
    tokens_per_second: z.number(),
    step_seconds: z.number(),
    worker_state: z.string(),
    allocated_bytes: z.int().nonnegative().optional().catch(undefined),
    utilization_percent: z.number().min(0).max(100).optional().catch(undefined),
  })
  .passthrough()
const event = base.extend({
  event_id: z.string(),
  event_type: z.string(),
  severity: z.string(),
  message: z.string(),
  metadata: z.record(z.string(), z.unknown()),
})
const jobSchema = z.object({
  id: z.string(),
  state: z.enum([
    'QUEUED',
    'STARTING',
    'RUNNING',
    'RECOVERING',
    'STOPPING',
    'STOPPED',
    'COMPLETED',
    'FAILED',
  ]),
  global_step: z.int(),
  generation: z.int(),
  config: z.object({
    profile: z.enum(['cpu_demo', 'quick']),
    device: z.enum(['cpu', 'cuda']),
    world_size: z.int().min(1).max(8),
  }),
  created: z.string(),
  started: z.string().nullable(),
  finished: z.string().nullable(),
  exit_code: z.int().nullable(),
  reason: z.string().nullable(),
  artifact_dir: z.string(),
})
const current = z.object({
  job: jobSchema,
  workers: z.array(base.extend({ state: z.string(), heartbeat_age: z.number() })),
})
export type Feed = {
  cursor: number
  latest: number
  job?: Job
  workers: Worker[]
  metrics: Metric[][]
  events: LogEvent[]
  demo: { failure?: LogEvent; restore?: LogEvent; resume?: LogEvent }
  terminal: boolean
}
export function emptyFeed(): Feed {
  return { cursor: 0, latest: 0, workers: [], metrics: [], events: [], demo: {}, terminal: false }
}

// Mutable, bounded producer. Consumers receive snapshots only on a batched flush.
export function applyFrame(data: Feed, id: string, input: unknown) {
  const { job_id, type, sequence, payload } = envelope.parse(input)
  if (job_id !== id) throw Error('Unexpected run')
  if (type === 'SNAPSHOT' || type === 'HEARTBEAT') {
    const { job, workers } = current.parse(payload)
    if (job.id !== id || sequence !== data.cursor) throw Error('Invalid state frame')
    if (type === 'SNAPSHOT') data.latest = z.int().min(sequence).parse(payload.latest)
    data.job = job
    data.workers = workers
  } else if (type === 'TERMINAL') {
    const job = current.shape.job.parse(payload.job)
    if (job.id !== id || sequence !== data.cursor || sequence < data.latest || !finished(job.state))
      throw Error('Incomplete terminal frame')
    data.job = job
    data.terminal = true
  } else {
    if (sequence <= data.cursor) return
    if (sequence !== data.cursor + 1) throw Error('Stream gap')
    if (type === 'METRIC') {
      const row = metric.parse(payload) as Metric
      if (row.rank < 0 || row.rank >= 8) throw Error('Invalid rank')
      const samples = (data.metrics[row.rank] ??= [])
      samples.push(row)
      if (samples.length > 2000) samples.shift()
    } else {
      const row = event.parse(payload)
      // Keep guide milestones after the bounded event buffer rotates.
      if (row.event_type === 'FAULT_INJECTED' && row.message === 'worker_crash')
        data.demo = { failure: row }
      const generation = data.demo.failure?.generation
      if (row.rank === 0 && generation != null && row.generation === generation + 1) {
        if (row.event_type === 'CHECKPOINT_RESTORED') data.demo = { ...data.demo, restore: row }
        if (row.event_type === 'RECOVERY_COMPLETED') data.demo = { ...data.demo, resume: row }
      }
      data.events.push(row)
      if (data.events.length > 500) data.events.shift()
    }
    data.cursor = sequence
  }
  return type
}
export function snapshot(feed: Feed): Feed {
  return { ...feed, metrics: feed.metrics.map((rows) => rows.slice()), events: feed.events.slice() }
}
