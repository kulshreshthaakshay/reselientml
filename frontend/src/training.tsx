import { useState } from 'react'
import { Link, useNavigate } from 'react-router'
import { Button } from '@astryxdesign/core/Button'
import { Network } from 'lucide-react'
import { useRead, useActive, useWrite } from './api'
import { bytes, type Job, type Launch } from './model.ts'
import { Choice, Problem, useParam } from './shared'

export function Training() {
  const [guide] = useParam('guide', '')
  const guided = guide === '1'
  const { resources, active } = useActive()
  const data = resources.data
  const ready = useRead('/ready', 15000)
  const [profile, setProfile] = useState<Launch['profile']>('cpu_demo')
  const [device, setDevice] = useState<Launch['device']>('cpu')
  const [world, setWorld] = useState(2)
  const gpu = !!data?.gpu_enabled && data.cuda_devices > 0
  const limit = Math.min(8, (device === 'cpu' ? data?.cpu_workers : data?.cuda_devices) ?? 0)
  const launch = useWrite<Job>('/jobs')
  const navigate = useNavigate()
  const enabled =
    !!data &&
    !data.busy &&
    ready.isSuccess &&
    resources.isSuccess &&
    world <= limit &&
    world > 0 &&
    (device === 'cpu' || gpu)
  return (
    <article className="page">
      <header className="intro">
        <h1>Training</h1>
        <p>Configure a single-host experiment.</p>
      </header>
      {guided ? (
        <aside className="guide">
          <div>
            <b>Guided demo</b> <strong>1 / 5</strong> Launch the CPU demonstration with two workers.
            You’ll follow live loss, crash a worker and inspect the automatic restart. This uses
            real compute and requires confirmation.
          </div>
          <Link to="/training" replace>
            Exit guide
          </Link>
        </aside>
      ) : (
        <Link className="guideLink" to="/training?guide=1">
          Start guided demo
        </Link>
      )}
      <section className="columns">
        <section className="stack">
          <h2>New experiment</h2>
          {data?.busy && (
            <p className="warn">
              Training capacity in use.{' '}
              {active && <Link to={'/jobs/' + active.id}>Watch current run</Link>}
            </p>
          )}
          <Choice
            title="Workload"
            value={profile}
            items={[
              ['cpu_demo', 'CPU demonstration'],
              ['quick', 'Quick run'],
            ]}
            onChange={(v) => {
              setProfile(v as Launch['profile'])
              setDevice('cpu')
              setWorld(2)
            }}
          />
          <p>
            {profile === 'cpu_demo'
              ? 'Longer training with time to inject faults and observe recovery.'
              : 'A shorter training run for CPU or enabled CUDA devices.'}
          </p>
          <Choice
            title="Device"
            value={device}
            items={
              gpu && profile === 'quick'
                ? [
                    ['cpu', 'CPU'],
                    ['cuda', 'CUDA'],
                  ]
                : [['cpu', 'CPU']]
            }
            onChange={(v) => {
              setDevice(v as Launch['device'])
              setWorld(v === 'cpu' ? 2 : 1)
            }}
          />
          {limit > 0 && (
            <Choice
              title="Workers"
              value={world > limit ? '' : String(world)}
              items={Array.from({ length: limit }, (_, i) => [String(i + 1), String(i + 1)])}
              onChange={(v) => setWorld(Number(v))}
            />
          )}
          {world > limit && data && <p className="warn">Select an available worker count.</p>}
          <p>
            {world === 1
              ? 'Single process without DDP'
              : world + ' distributed workers using ' + (device === 'cpu' ? 'Gloo' : 'NCCL')}
          </p>
          <footer>
            <Button
              label={launch.isPending ? 'Launching…' : 'Launch training'}
              isDisabled={!enabled || launch.isPending}
              onClick={() =>
                launch.mutate(
                  { profile, device, world_size: world },
                  { onSuccess: (j) => navigate('/jobs/' + j.id + (guided ? '?guide=1' : '')) },
                )
              }
            />
          </footer>
          <Problem error={launch.error || ready.error || resources.error} />
        </section>
        <aside className="stack">
          <h2>Service capacity</h2>
          {!data ? (
            <p role="status">
              {resources.isError ? 'Service capacity unavailable' : 'Waiting for resources'}
            </p>
          ) : (
            <dl>
              <dt>Training slot</dt>
              <dd>{data.busy ? 'Busy' : 'Available'}</dd>
              <dt>CPU worker limit</dt>
              <dd>{data.cpu_workers}</dd>
              <dt>CUDA devices</dt>
              <dd>{data.gpu_enabled ? data.cuda_devices : 'Disabled'}</dd>
              <dt>Runtime limit</dt>
              <dd>{data.runtime_seconds} s</dd>
              <dt>Available storage</dt>
              <dd>{bytes(data.available_bytes)}</dd>
            </dl>
          )}
          <Link to="/architecture">
            <Network />
            How the workers coordinate
          </Link>
        </aside>
      </section>
    </article>
  )
}
