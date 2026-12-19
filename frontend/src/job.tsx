import { lazy, Suspense, useState } from 'react'
import { Link, NavLink, useNavigate, useParams } from 'react-router'
import { Button } from '@astryxdesign/core/Button'
import { AlertDialog } from '@astryxdesign/core/AlertDialog'
import { ArrowLeft, RotateCcw, Server, ChevronRight } from 'lucide-react'
import { ApiError, useRun, useRead, useWrite } from './api'
import type { Feed } from './feed'
import { Guide } from './guide'
import { useStream } from './stream'
import {
  bytes,
  eligible,
  finished,
  label,
  latestUtilization,
  number,
  waiting,
  type Job,
  type LogEvent,
  type Snapshot,
  type Receipt,
  type Fault,
  type Summary,
  type Worker,
  type Metric,
} from './model.ts'
import { Choice, Problem, stamp, State, useParam, usePage } from './shared'
const Trace = lazy(() => import('./trace'))

export default function JobView() {
  const { id = '' } = useParams()
  if (!/^[a-f0-9]{32}$/.test(id))
    return (
      <p className="empty">
        Invalid run ID. <Link to="/history">View history</Link>
      </p>
    )
  return <Workspace id={id} key={id} />
}

function Workspace({ id }: { id: string }) {
  const { '*': tab = '' } = useParams()
  const path = '/jobs/' + id
  const job = useRun(id)
  if (!job.data)
    return (
      <section className="empty">
        {job.isPending ? (
          'Loading experiment…'
        ) : (
          <>
            <Problem error={job.error} />
            <Link to="/history">View history</Link>
          </>
        )}
      </section>
    )
  return <Run initial={job.data} path={path} tab={tab} error={job.error} />
}

function Run({
  initial,
  path,
  tab,
  error,
}: {
  initial: Job
  path: string
  tab: string
  error: Error | null
}) {
  const [guide] = useParam('guide', '')
  const guided = guide === '1'
  const suffix = guided ? '?guide=1' : ''
  const navigate = useNavigate()
  const { feed, status } = useStream(initial.id)
  const disconnected = ['Reconnecting', 'Stream denied', 'Stale', 'Resynchronizing'].includes(
    status,
  )
  const job =
    finished(initial.state) || disconnected || initial.state === 'STOPPING'
      ? initial
      : (feed.job ?? initial)
  const done = finished(job.state)
  const stop = useWrite<Job>(path + '/stop')
  const [confirm, setConfirm] = useState(false)
  const needsManifest = tab === 'checkpoints' || tab === 'faults' || guided
  const cmds = useRead<Receipt[]>(
    path + '/commands',
    done ? false : 5000,
    needsManifest || (!done && !tab),
  )
  const pending = cmds.data?.some(waiting)
  const checkpoints = useRead<Snapshot[]>(
    path + '/checkpoints',
    !done && disconnected ? 15000 : false,
    needsManifest,
  )
  const checkpoint = useWrite<Receipt>(path + '/checkpoint')
  const summary = useRead<Summary>(path + '/summary', false, done)
  const beats = useRead<Worker[]>(path + '/workers', done ? false : 10000, disconnected)
  const allowed =
    !pending &&
    !checkpoint.isPending &&
    !stop.isPending &&
    !stop.isSuccess &&
    cmds.isSuccess &&
    (!needsManifest || checkpoints.isSuccess) &&
    job.state === 'RUNNING' &&
    status === 'Connected' &&
    !error
  const disabledReason = done
    ? 'This experiment has ended.'
    : job.state !== 'RUNNING'
      ? 'Wait for the job to be running.'
      : pending
        ? 'Another command is pending.'
        : !allowed
          ? 'Waiting for fresh service data.'
          : ''
  const snapshots = checkpoints.data ?? []
  const gone = error instanceof ApiError && error.status === 404
  const receipt = cmds.data?.find((r) => r.id === checkpoint.data?.id) ?? checkpoint.data
  const actions = (
    <Button
      variant="secondary"
      size="sm"
      label="Request checkpoint"
      isDisabled={!allowed}
      onClick={() => checkpoint.mutate(undefined)}
    />
  )
  if (gone)
    return (
      <p className="empty">
        This job is no longer retained. <Link to="/history">Return to history</Link>
      </p>
    )
  return (
    <article className="page">
      <Link className="back" to="/history">
        <ArrowLeft />
        History
      </Link>
      <header className="between runheader">
        <section className="actions">
          <h1 title={job.id}>
            Run <code>{job.id.slice(0, 8)}</code>
          </h1>
          <State state={job.state} />
        </section>
        <section className="actions">
          <small aria-live="polite" className={disconnected ? 'warn' : ''}>
            {status}
          </small>
          {!done && (
            <Button
              variant="secondary"
              size="sm"
              label="Stop training"
              isDisabled={stop.isPending || stop.isSuccess || job.state === 'STOPPING' || !!error}
              onClick={() => setConfirm(true)}
            />
          )}
        </section>
      </header>
      <p className="metadata">
        {job.config.profile} / {job.config.device.toUpperCase()} / {job.config.world_size}{' '}
        {job.config.world_size === 1 ? 'worker' : 'workers'} / Generation {job.generation}
      </p>
      <nav className="tabs" aria-label="Experiment sections">
        {['', 'workers', 'faults', 'checkpoints', 'recovery'].map((key) => (
          <NavLink key={key} end to={path + (key ? '/' + key : '') + suffix}>
            {key ? label(key) : 'Monitor'}
          </NavLink>
        ))}
      </nav>
      {guided && (
        <Guide
          job={job}
          feed={feed}
          tab={tab}
          status={status}
          hasCheckpoint={snapshots.length > 0}
          commands={cmds.data ?? []}
        />
      )}
      {disconnected && (
        <p className="warn" role="status">
          Stream unavailable. Showing last known readings. Check your connection and the allowed
          browser origins.
        </p>
      )}
      {status === 'Replaying' && <p>Reading recorded data through sequence {feed.latest}…</p>}
      {job.reason && <p className="bad">{job.reason}</p>}
      {!done && receipt && (
        <p role="status">
          Checkpoint requested. Receipt {receipt.id.slice(0, 8)} / {receipt.status}
        </p>
      )}
      <Problem
        error={
          error ||
          cmds.error ||
          (needsManifest ? checkpoints.error : null) ||
          stop.error ||
          checkpoint.error
        }
      />
      {!tab ? (
        <>
          <Monitor feed={feed} job={job} result={summary.data} path={path} offline={disconnected} />
          {!done && (
            <footer className="actions commandbar">
              {actions}
              <Link to={path + '/faults' + suffix}>
                Inject a fault
                <ChevronRight />
              </Link>
              <small>{disabledReason}</small>
            </footer>
          )}
        </>
      ) : tab === 'workers' ? (
        <Workers rows={disconnected ? (beats.data ?? []) : feed.workers} feed={feed} job={job} />
      ) : tab === 'checkpoints' ? (
        <>
          <header className="between">
            <h2>Retained checkpoints</h2>
            {!done && actions}
          </header>
          {!done && <small>{disabledReason}</small>}
          {checkpoints.isLoading ? <p>Loading manifest…</p> : <Snapshots items={snapshots} />}
          <Receipts rows={cmds.data ?? []} />
        </>
      ) : tab === 'faults' ? (
        <section className="columns">
          <FaultControl
            job={job}
            path={path}
            reason={disabledReason}
            count={snapshots.length}
            onCrash={guided ? () => navigate(path + '/recovery' + suffix) : undefined}
          />
          <Receipts rows={cmds.data ?? []} />
        </section>
      ) : tab === 'recovery' ? (
        <Recovery feed={feed} path={path} result={summary.data} done={done} />
      ) : (
        <Link to={path}>Open monitor</Link>
      )}
      {done && summary.error && (
        <p className="warn">
          The engine summary is unavailable. Recorded events are still accessible.
        </p>
      )}
      <AlertDialog
        isOpen={confirm}
        onOpenChange={setConfirm}
        title="Stop training?"
        description="Request a final checkpoint and stop the whole group. Training can be terminated if the grace period expires."
        actionLabel="Stop group"
        onAction={() => {
          setConfirm(false)
          stop.mutate(undefined)
        }}
      />
    </article>
  )
}

function Monitor({
  feed,
  job,
  result,
  path,
  offline,
}: {
  feed: Feed
  job: Job
  result?: Summary
  path: string
  offline: boolean
}) {
  const [guide] = useParam('guide', '')
  const recovery = path + '/recovery' + (guide === '1' ? '?guide=1' : '')
  const metrics = feed.metrics[0] ?? []
  const row = metrics.at(-1)
  const throughput = result?.training_tokens_per_second
  return (
    <>
      <section className="stats">
        {[
          ['Step', number(result?.last_step ?? row?.global_step ?? job.global_step)],
          ['Loss', number(result?.final_loss ?? row?.loss, 4)],
          ['Learning rate', row ? row.lr.toExponential(2) : '—'],
          [
            throughput != null ? 'Training tokens/s' : 'Rank 0 tokens/s',
            number(throughput ?? row?.tokens_per_second),
          ],
          ['Step latency', row ? number(row.step_seconds * 1000, 1) + ' ms' : '—'],
        ].map(([key, v]) => (
          <article key={key}>
            <small>{key}</small>
            <output>{v}</output>
          </article>
        ))}
      </section>
      <section className="columns monitor">
        <section>
          <Suspense fallback={<p>Loading chart…</p>}>
            <Trace rows={metrics} ended={finished(job.state)} />
          </Suspense>
          <details>
            <summary>Latest rank 0 samples</summary>
            <Samples items={metrics.slice(-20).reverse()} />
          </details>
          {offline && <HistoryRecords path={path} active={!finished(job.state)} kind="metrics" />}
        </section>
        <aside>
          <header className="between">
            <h2>Event stream</h2>
            <Link to={recovery}>All events</Link>
          </header>
          <Events rows={feed.events.slice(-8).reverse()} />
        </aside>
      </section>
      {result && (
        <section className="between result">
          <p>
            Runtime {number(result.runtime_seconds, 2)} s / Lost {result.lost_steps} steps /
            Recomputed {result.recomputed_steps}
          </p>
          <Link to={recovery}>
            Inspect recovery
            <ChevronRight />
          </Link>
        </section>
      )}
    </>
  )
}
function Workers({ rows, job, feed }: { rows: Worker[]; job: Job; feed: Feed }) {
  const [rank, pick] = useParam('rank', '0')
  const ranks = Array.from({ length: job.config.world_size }, (_, i) => i)
  const index = ranks.includes(Number(rank)) ? Number(rank) : 0
  const selected = rows.find((w) => w.rank === index)
  const samples = feed.metrics[index] ?? []
  const row = samples.at(-1)
  const utilization =
    job.config.device === 'cuda' ? latestUtilization(samples, job.generation) : undefined
  return (
    <section className="columns">
      <section className="stack">
        <h2>Worker group</h2>
        <header className="group">
          <Server />
          Local host /{' '}
          {job.config.world_size === 1
            ? 'Single process'
            : job.config.device === 'cpu'
              ? 'Gloo'
              : 'NCCL'}
        </header>
        {ranks.map((i) => {
          const worker = rows.find((w) => w.rank === i)
          return (
            <button
              key={i}
              className="worker"
              aria-pressed={i === index}
              onClick={() => pick(String(i))}
            >
              <Server />
              Rank {i}
              <State state={worker?.state ?? 'No heartbeat'} />{' '}
              <code>Step {worker?.global_step ?? '—'}</code>
            </button>
          )
        })}
      </section>
      <aside className="stack">
        <h2>Rank {index}</h2>
        <p>
          {finished(job.state)
            ? 'Last reported worker state'
            : index === 0
              ? 'Coordinates commands and publishes checkpoints.'
              : 'Participates in synchronized updates and checkpoints.'}
        </p>
        <dl>
          <dt>Generation</dt>
          <dd>{selected?.generation ?? '—'}</dd>
          <dt>Last heartbeat (UTC)</dt>
          <dd>{selected ? stamp(selected.timestamp) : '—'}</dd>
          {!finished(job.state) && (
            <>
              <dt>Age at observation</dt>
              <dd>{selected ? number(selected.heartbeat_age, 1) + ' s' : '—'}</dd>
            </>
          )}
          <dt>Latest measured step</dt>
          <dd>{row?.global_step ?? '—'}</dd>
          <dt>Step latency</dt>
          <dd>{row ? number(row.step_seconds * 1000, 1) + ' ms' : '—'}</dd>
          {job.config.device === 'cuda' && (
            <>
              <dt>Allocated memory</dt>
              <dd>{bytes(row?.generation === job.generation ? row.allocated_bytes : undefined)}</dd>
              <dt>GPU utilization</dt>
              <dd>
                {utilization
                  ? `${utilization.utilization_percent}% at step ${utilization.global_step}`
                  : 'Unavailable'}
              </dd>
            </>
          )}
        </dl>
      </aside>
    </section>
  )
}
const effects = {
  worker_crash: 'The selected process will exit. The whole worker group must restart.',
  nan_loss: 'A nonfinite loss will interrupt the update and trigger the configured anomaly policy.',
  straggler: 'The selected worker will wait, delaying the next synchronized update.',
  checkpoint_corruption:
    'Rank 0 will damage the latest snapshot and exit. Recovery requires a valid older checkpoint.',
  checkpoint_interruption:
    'Rank 0 will exit before manifest publication. The new payload will remain uncommitted.',
}
function FaultControl({
  job,
  path,
  reason,
  count,
  onCrash,
}: {
  job: Job
  path: string
  reason: string
  count: number
  onCrash?: () => void
}) {
  const [kind, change] = useState<Fault['type']>('worker_crash')
  const [rank, target] = useState('0')
  const [seconds, duration] = useState('5')
  const [confirm, open] = useState(false)
  const [command, assign] = useState<string>()
  const fault = useWrite<Receipt>(path + '/faults')
  const checkpoint = kind.startsWith('checkpoint')
  const guard =
    reason ||
    eligible(kind, count) ||
    (kind === 'straggler' && !(Number(seconds) > 0 && Number(seconds) <= 10)
      ? 'Duration must be greater than zero and at most ten seconds.'
      : '')
  function reset() {
    assign(undefined)
    fault.reset()
  }
  function submit() {
    open(false)
    if (guard || fault.isPending) return
    const id = command ?? crypto.randomUUID()
    assign(id)
    fault.mutate(
      {
        type: kind,
        rank: Number(rank),
        command_id: id,
        ...(kind === 'straggler' ? { duration_seconds: Number(seconds) } : {}),
      },
      {
        onSuccess: () => {
          assign(undefined)
          if (kind === 'worker_crash') onCrash?.()
        },
      },
    )
  }
  return (
    <section className="stack">
      <h2>Fault injection</h2>
      <Choice
        title="Fault type"
        value={kind}
        items={Object.keys(effects).map((k) => [k, k === 'nan_loss' ? 'NaN loss' : label(k)])}
        onChange={(v) => {
          change(v as Fault['type'])
          target('0')
          reset()
        }}
      />
      <Choice
        title="Target worker"
        value={rank}
        items={Array.from({ length: checkpoint ? 1 : job.config.world_size }, (_, i) => [
          String(i),
          'Rank ' + i,
        ])}
        onChange={(v) => {
          target(v)
          reset()
        }}
      />
      {kind === 'straggler' && (
        <label>
          Duration in seconds
          <input
            type="number"
            min="0.01"
            max="10"
            step="any"
            value={seconds}
            onChange={(e) => {
              duration(e.target.value)
              reset()
            }}
          />
        </label>
      )}
      <p>{effects[kind]}</p>
      <footer>
        <Button
          label="Review fault"
          isDisabled={!!guard || fault.isPending}
          onClick={() => open(true)}
        />
      </footer>
      {guard && <p className="quiet">{guard}</p>}
      {fault.data && (
        <p role="status">Accepted for processing. Receipt {fault.data.id.slice(0, 8)}</p>
      )}
      <Problem error={fault.error} />
      <AlertDialog
        isOpen={confirm}
        onOpenChange={open}
        title={'Inject ' + label(kind).toLowerCase() + ' on rank ' + rank + '?'}
        description={
          effects[kind] +
          (kind === 'straggler'
            ? ' Delay ' + seconds + ' seconds.'
            : ' Work since the previous valid checkpoint may be lost.')
        }
        actionLabel="Inject fault"
        onAction={submit}
      />
    </section>
  )
}
function Receipts({ rows }: { rows: Receipt[] }) {
  return (
    <aside>
      <h2>Command receipts</h2>
      <p>Acceptance confirms submission. Check the outcome in the event stream.</p>
      {rows.length === 0 && <p className="empty">No commands submitted.</p>}
      {rows.map((r) => (
        <details key={r.id}>
          <summary>
            {label(String(r.spec.type))} / {r.status} <code>{r.id.slice(0, 8)}</code>
          </summary>
          <p>{stamp(r.created)} UTC</p>
          <p>{r.result ?? 'No execution result'}</p>
          <code>{r.id}</code>
        </details>
      ))}
    </aside>
  )
}
function Snapshots({ items }: { items: Snapshot[] }) {
  if (!items.length) return <p className="empty">No committed checkpoint yet.</p>
  return (
    <section className="scroll">
      <table>
        <thead>
          <tr>
            <th>Step</th>
            <th>Published (UTC)</th>
            <th>Size</th>
            <th>Retention</th>
            <th>Snapshot</th>
          </tr>
        </thead>
        <tbody>
          {items.map((s) => (
            <tr key={s.id}>
              <td>{number(s.step)}</td>
              <td>{stamp(s.timestamp)}</td>
              <td>{bytes(s.size)}</td>
              <td>
                {[s.best ? 'Best' : '', s.final ? 'Final' : ''].filter(Boolean).join(', ') ||
                  'Recent'}
              </td>
              <td>
                <details>
                  <summary>{s.id.slice(0, 8)}</summary>
                  <p>{s.id}</p>
                  <p>SHA-256</p>
                  <code>{s.sha256}</code>
                </details>
              </td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
function Events({ rows }: { rows: LogEvent[] }) {
  if (!rows.length) return <p className="empty">No recorded events yet.</p>
  return (
    <section className="events">
      {rows.map((e) => (
        <details key={e.event_id}>
          <summary>
            <time title={e.timestamp}>{e.timestamp.slice(11, 23)}</time>
            <strong
              className={
                e.severity === 'ERROR'
                  ? 'bad'
                  : e.severity === 'WARNING'
                    ? 'warn'
                    : e.event_type.startsWith('RECOVERY')
                      ? 'selected'
                      : ''
              }
            >
              {label(e.event_type)}
            </strong>
            <small title={e.rank < 0 ? 'Service' : 'Worker rank'}>
              {e.rank === -1 ? 'Sup' : e.rank === -2 ? 'Cmd' : 'R' + e.rank}
            </small>
          </summary>
          <p>
            {e.rank === -1 ? 'Supervisor' : e.rank === -2 ? 'Command spool' : 'Rank ' + e.rank} / g
            {e.generation} / Step {e.global_step}
          </p>
          <p>{e.message}</p>
          {Object.keys(e.metadata).length > 0 && <pre>{JSON.stringify(e.metadata, null, 2)}</pre>}
        </details>
      ))}
    </section>
  )
}
function Samples({ items }: { items: Metric[] }) {
  return (
    <section className="scroll">
      <table>
        <thead>
          <tr>
            {['Generation', 'Rank', 'Step', 'Loss', 'Tokens/s', 'Step ms'].map((k) => (
              <th key={k}>{k}</th>
            ))}
          </tr>
        </thead>
        <tbody>
          {items.map((m) => (
            <tr key={m.timestamp + m.rank}>
              <td>{m.generation}</td>
              <td>{m.rank}</td>
              <td>{m.global_step}</td>
              <td>{number(m.loss, 5)}</td>
              <td>{number(m.tokens_per_second)}</td>
              <td>{number(m.step_seconds * 1000, 1)}</td>
            </tr>
          ))}
        </tbody>
      </table>
    </section>
  )
}
function HistoryRecords({
  path,
  kind,
  active,
}: {
  path: string
  active: boolean
  kind: 'metrics' | 'events'
}) {
  const page = usePage(kind, 50)
  const query = useRead<(Metric | LogEvent)[]>(path + '/' + kind + page.qs, active ? 10000 : false)
  return (
    <section className="records">
      <h2>Recorded {kind}</h2>
      <Problem error={query.error} />
      {query.data &&
        (kind === 'events' ? (
          <Events rows={query.data as LogEvent[]} />
        ) : (
          <Samples items={query.data as Metric[]} />
        ))}
      {page.buttons(query.data?.length ?? 0)}
    </section>
  )
}
function Recovery({
  feed,
  path,
  result,
  done,
}: {
  feed: Feed
  path: string
  result?: Summary
  done: boolean
}) {
  const [kind, choose] = useParam('records', 'events')
  const recent = feed.events
    .filter((e) =>
      /RECOVERY|WORKER_FAILED|CHECKPOINT_RESTORED|FAULT_INJECTED|ANOMALY_DETECTED/.test(
        e.event_type,
      ),
    )
    .slice(-10)
    .reverse()
  return (
    <section className="columns">
      <section className="stack">
        <h2>Recovery timeline</h2>
        {result && (
          <p>
            {result.lost_steps} lost steps / {result.recomputed_steps} recomputed
          </p>
        )}
        {result?.recoveries?.map((a) => {
          const start = a.restored_step
          const end = start == null || a.lost_steps == null ? null : start + a.lost_steps
          return (
            <article className="attempt" key={a.generation}>
              <h3>
                <RotateCcw />
                Generation {a.generation} / {a.success ? 'Recovered' : 'Incomplete'}
              </h3>
              <p>
                {a.recovery_seconds != null
                  ? number(a.recovery_seconds, 3) + ' s to resume'
                  : 'No recovery duration recorded'}
              </p>
              {start != null && end != null && (
                <>
                  <p>
                    Restored at step {start}. Previous group reached {end}.
                  </p>
                  {a.lost_steps === 0 ? (
                    <p>No steps lost.</p>
                  ) : (
                    <section
                      className="lanes"
                      aria-label="Optimizer steps repeated across generations"
                    >
                      <header className="between">
                        <code>Step {start}</code>
                        <code>Step {end}</code>
                      </header>
                      <section>
                        {[a.lost_steps, a.recomputed_steps].map((n, i) => {
                          const x = 100 * Math.min(1, (n ?? 0) / Math.max(1, end - start))
                          return (
                            <article key={i}>
                              <small>
                                Generation {a.generation - 1 + i} / {n}{' '}
                                {i ? 'steps repeated' : 'steps lost'}
                              </small>
                              <svg
                                aria-hidden="true"
                                viewBox="0 0 100 12"
                                preserveAspectRatio="none"
                              >
                                <line x1="0" y1="6" x2={x} y2="6" />
                                <rect x={Math.max(0, x - 1.5)} width="1.5" height="12" />
                              </svg>
                            </article>
                          )
                        })}
                      </section>
                    </section>
                  )}
                </>
              )}
            </article>
          )
        })}
        {!done && <p>Recovery totals are published at the end of training.</p>}
        {recent.length ? <Events rows={recent} /> : <p>No recent recovery events in the stream.</p>}
      </section>
      <aside className="stack">
        <Choice
          title="Record history"
          value={kind}
          items={[
            ['events', 'Events'],
            ['metrics', 'Metrics'],
          ]}
          onChange={choose}
        />
        <HistoryRecords
          path={path}
          active={!done}
          kind={kind === 'metrics' ? 'metrics' : 'events'}
        />
      </aside>
    </section>
  )
}
