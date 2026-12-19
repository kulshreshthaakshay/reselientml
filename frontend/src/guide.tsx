import { Link } from 'react-router'
import type { Feed } from './feed'
import { finished, type Job, type Receipt } from './model.ts'

export function Guide({
  job,
  feed,
  tab,
  status,
  hasCheckpoint,
  commands,
}: {
  job: Job
  feed: Feed
  tab: string
  status: string
  hasCheckpoint: boolean
  commands: Receipt[]
}) {
  const base = '/jobs/' + job.id
  const { failure, restore, resume } = feed.demo
  const ended = finished(job.state)
  const latest = commands.find((c) => c.spec.type === 'worker_crash')
  const route = (section: string, action: string) => (
    <Link to={base + section + '?guide=1'}>{action}</Link>
  )
  function instruction() {
    if (job.state === 'FAILED' || job.state === 'STOPPED' || job.state === 'STOPPING')
      return (
        <>
          This run{' '}
          {job.state === 'FAILED' ? 'failed' : job.state === 'STOPPED' ? 'stopped' : 'is stopping'}.{' '}
          {route('/recovery', 'Inspect recorded events')}
        </>
      )
    if (status !== 'Connected' && status !== 'Recorded')
      return <>Waiting for the event stream before continuing.</>
    if (resume && restore && resume.generation === restore.generation)
      return (
        <>
          <strong>5 / 5</strong> Restored step {restore.global_step}. Generation {resume.generation}{' '}
          resumed at step {resume.global_step}.
          {tab
            ? route('', ended ? 'View final metrics' : 'Watch resumed training')
            : route('/recovery', 'Inspect recovery')}
          {!ended && <small>Let training finish or use Stop training to release the slot.</small>}
        </>
      )
    if (ended) return <>This run completed. {route('/recovery', 'Review its timeline')}</>
    if (
      failure ||
      job.state === 'RECOVERING' ||
      (latest && ['pending', 'claimed', 'completed'].includes(latest.status))
    )
      return (
        <>
          <strong>4 / 5</strong>{' '}
          {restore
            ? 'Checkpoint restored at step ' +
              restore.global_step +
              '. Waiting for a successful update.'
            : failure
              ? 'Worker failure injected at step ' +
                failure.global_step +
                '. Watch for checkpoint restoration.'
              : 'Waiting for the workers to report recovery.'}
          {tab !== 'recovery' && route('/recovery', 'Inspect recovery')}
        </>
      )
    if (!feed.metrics[0]?.length)
      return (
        <>
          <strong>2 / 5</strong> Waiting for the first optimizer step.{' '}
          {tab && route('', 'Open monitor')}
        </>
      )
    if (!hasCheckpoint)
      return (
        <>
          <strong>2 / 5</strong> Follow loss and throughput while the first checkpoint is written.{' '}
          {tab ? route('', 'View metrics') : route('/checkpoints', 'Inspect checkpoints')}
        </>
      )
    return (
      <>
        <strong>3 / 5</strong> A checkpoint is available.{' '}
        {tab === 'faults' ? (
          'Review the worker crash on rank 0, then confirm the injection. The entire group will restart.'
        ) : (
          <>
            Inspect the saved step and choose a worker crash.{' '}
            {tab !== 'checkpoints' && route('/checkpoints', 'View checkpoints')}{' '}
            {route('/faults', 'Choose worker failure')}
          </>
        )}
      </>
    )
  }
  return (
    <aside className="guide" aria-label="Guided demo">
      <div role="status">
        <b>Guided demo</b> {instruction()}
      </div>
      <Link to={base + (tab ? '/' + tab : '')} replace>
        Exit guide
      </Link>
    </aside>
  )
}
