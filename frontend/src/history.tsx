import { Link, useSearchParams } from 'react-router'
import { useQuery } from '@tanstack/react-query'
import { ChevronRight } from 'lucide-react'
import { request, useRead } from './api'
import { type Job, type Summary, finished, label, number } from './model.ts'
import { Problem, stamp, State } from './shared'
import { historyStats } from './historyStats.ts'

declare const __PROFILE_STEPS__: Record<string, number | null>
const filters = [
  ['workload', 'Workload', ['cpu_demo', 'quick']],
  ['device', 'Device', ['cpu', 'cuda']],
  [
    'state',
    'State',
    ['QUEUED', 'STARTING', 'RUNNING', 'RECOVERING', 'STOPPING', 'COMPLETED', 'FAILED', 'STOPPED'],
  ],
] as const
const size = 10

function RunRow({ job }: { job: Job }) {
  const path = '/jobs/' + job.id
  // Summaries are immutable once published. Only fetch the visible terminal rows.
  const summary = useQuery<Summary>({
    queryKey: [path + '/summary'],
    queryFn: ({ signal }) => request(path + '/summary', { signal }),
    enabled: finished(job.state),
    staleTime: Infinity,
  })
  const { steps, total, provisional, runtime, count, latency } = historyStats(
    job,
    summary.data,
    __PROFILE_STEPS__[job.config.profile],
  )
  const placeholder = summary.isFetching ? '…' : '—'
  return (
    <tr>
      <td>
        <Link to={path} title={job.id}>
          {job.id.slice(0, 8)}
          <ChevronRight />
        </Link>
      </td>
      <td>
        <State state={job.state} />
      </td>
      <td>
        {number(steps)} / {number(total)}
        {provisional ? '*' : ''}
      </td>
      <td>{job.config.profile}</td>
      <td>{job.config.device.toUpperCase()}</td>
      <td>{job.config.world_size}</td>
      <td>{runtime == null ? placeholder : number(runtime, 2) + ' s'}</td>
      <td>{count ?? placeholder}</td>
      <td>{latency == null ? placeholder : number(latency, 3) + ' s'}</td>
      <td>{job.generation}</td>
      <td>{stamp(job.created)}</td>
      <td>{job.exit_code ?? '—'}</td>
    </tr>
  )
}
export default function History() {
  // Retention is capped at 100, below the API's 200-row page limit.
  const jobs = useRead<Job[]>('/jobs?limit=200', 15000)
  const [params, set] = useSearchParams()
  const value = (key: string) => params.get(key) ?? ''
  const rows = (jobs.data ?? []).filter(
    (j) =>
      (!value('workload') || j.config.profile === value('workload')) &&
      (!value('device') || j.config.device === value('device')) &&
      (!value('state') || j.state === value('state')),
  )
  const pages = Math.max(1, Math.ceil(rows.length / size))
  const page = Math.min(pages, Math.max(1, parseInt(value('page'), 10) || 1))
  const hasFilters = filters.some(([k]) => !!value(k))
  function update(key: string, next: string) {
    const p = new URLSearchParams(params)
    if (key !== 'page') p.delete('page')
    if (next) p.set(key, next)
    else p.delete(key)
    set(p, { replace: true })
  }
  return (
    <article className="page history">
      <header className="intro between">
        <h1>Experiment history</h1>
        <Link to="/training" className="primary">
          New experiment
        </Link>
      </header>
      <section aria-label="Filter experiments" className="filters">
        {filters.map(([key, name, items]) => (
          <label key={key}>
            {name}
            <select value={value(key)} onChange={(e) => update(key, e.target.value)}>
              <option value="">All</option>
              {items.map((item) => (
                <option key={item} value={item}>
                  {key === 'device'
                    ? item.toUpperCase()
                    : item === 'cpu_demo'
                      ? 'CPU demo'
                      : label(item)}
                </option>
              ))}
            </select>
          </label>
        ))}
        {hasFilters && (
          <button className="link" onClick={() => set({}, { replace: true })}>
            Clear filters
          </button>
        )}
        {jobs.data && (
          <small role="status">
            {rows.length} of {jobs.data.length} runs
          </small>
        )}
      </section>
      {jobs.data && jobs.error && (
        <p className="warn" role="alert">
          Refresh failed. Showing the last recorded list.
        </p>
      )}
      <Problem error={jobs.error} />
      {jobs.isPending ? (
        <p className="empty" role="status">
          Loading experiments…
        </p>
      ) : !jobs.data ? (
        <p className="empty">
          Experiment history is unavailable.{' '}
          <button className="link" onClick={() => void jobs.refetch()}>
            Retry
          </button>
        </p>
      ) : !jobs.data.length ? (
        <p className="empty">
          No retained experiments. <Link to="/training?guide=1">Start a guided demo</Link>
        </p>
      ) : !rows.length ? (
        <p className="empty">No experiments match these filters.</p>
      ) : (
        <>
          <section className="scroll" role="region" aria-label="Experiment results" tabIndex={0}>
            <table>
              <thead>
                <tr>
                  {[
                    'Run',
                    'State',
                    'Steps / total',
                    'Workload',
                    'Device',
                    'Workers',
                    'Runtime',
                    'Recoveries',
                    'Last recovery',
                    'Generation',
                    'Created (UTC)',
                    'Exit',
                  ].map((name) => (
                    <th key={name} scope="col">
                      {name}
                    </th>
                  ))}
                </tr>
              </thead>
              <tbody>
                {rows.slice((page - 1) * size, page * size).map((job) => (
                  <RunRow job={job} key={job.id} />
                ))}
              </tbody>
            </table>
          </section>
          <footer className="between">
            <small>
              * Profile default at build time. A dash means no recorded value. Recovery time covers
              the last successful restart.
            </small>
            {pages > 1 && (
              <nav className="actions" aria-label="History pages">
                <button
                  className="link"
                  disabled={page <= 1}
                  onClick={() => update('page', String(page - 1))}
                >
                  Previous
                </button>
                {page} / {pages}
                <button
                  className="link"
                  disabled={page >= pages}
                  onClick={() => update('page', String(page + 1))}
                >
                  Next
                </button>
              </nav>
            )}
          </footer>
        </>
      )}
    </article>
  )
}
