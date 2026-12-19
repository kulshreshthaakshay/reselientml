import type { components } from './api.generated'
type Schemas = components['schemas']
export type Job = Schemas['Job']
export type Launch = Required<Schemas['Launch']>
export type Fault = Schemas['Fault']
export type Receipt = Schemas['Command']
export type Snapshot = Schemas['Checkpoint']
export type Worker = Schemas['Worker']
export type Resources = Schemas['Resources']
export type Metric = Schemas['Metric'] & {
  allocated_bytes?: number
  utilization_percent?: number
  validation_loss?: number
}

// NVML is sampled less often than optimizer metrics. Never reuse a previous process's sample.
export function latestUtilization(rows: Metric[], generation: number) {
  for (let i = rows.length - 1; i >= 0; i--) {
    const row = rows[i]
    if (row.generation !== generation) break
    if (row.utilization_percent != null) return row
  }
}
export type LogEvent = Schemas['Event']
export type Attempt = {
  generation: number
  restored_step: number | null
  lost_steps: number | null
  recomputed_steps: number
  success: boolean
  recovery_seconds: number | null
}
export type Summary = Schemas['Summary'] & {
  recoveries?: Attempt[]
  successful_recoveries?: number
  training_tokens_per_second?: number | null
  final_loss?: number | null
  last_step?: number | null
  checkpoint_count?: number
}
export const finished = (state: string) => ['COMPLETED', 'FAILED', 'STOPPED'].includes(state)
export const waiting = (c: Receipt) => ['pending', 'claimed'].includes(c.status)
export const label = (v: string) =>
  v
    .replaceAll('_', ' ')
    .toLowerCase()
    .replace(/^./, (x) => x.toUpperCase())
export const number = (v: number | undefined | null, digits = 0) =>
  v == null
    ? '—'
    : v.toLocaleString('en-US', { minimumFractionDigits: digits, maximumFractionDigits: digits })
export function bytes(v?: number) {
  if (v == null) return '—'
  if (v < 1024) return v + ' B'
  const i = Math.min(3, Math.floor(Math.log2(v) / 10))
  return number(v / 1024 ** i, 1) + ' ' + ['B', 'KiB', 'MiB', 'GiB'][i]
}
export function eligible(kind: Fault['type'], checkpoints: number) {
  const required = kind === 'checkpoint_corruption' ? 2 : kind === 'straggler' ? 0 : 1
  return checkpoints >= required
    ? ''
    : required === 2
      ? 'Wait for two committed checkpoints.'
      : 'Wait for a committed checkpoint.'
}
