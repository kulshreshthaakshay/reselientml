import type { Job, Summary } from './model.ts'

export function historyStats(
  job: Pick<Job, 'state' | 'global_step'>,
  summary: Summary | undefined,
  profileTarget: number | null,
) {
  const steps = summary?.last_step ?? job.global_step
  const complete = job.state === 'COMPLETED' && steps > 0
  const total = complete
    ? steps
    : profileTarget != null && steps <= profileTarget
      ? profileTarget
      : null
  const successes = summary?.recoveries?.filter((a) => a.success)
  return {
    steps,
    total,
    provisional: !complete && total != null,
    runtime: summary?.runtime_seconds,
    count: summary?.successful_recoveries ?? successes?.length,
    latency: successes?.at(-1)?.recovery_seconds,
  }
}
