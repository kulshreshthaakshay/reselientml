import { useEffect, useRef, useState } from 'react'
import { useLocation } from 'react-router'
import { board } from './backplane.js'

// Indices match the board sockets. The browser is a client, the other components
// share a single training host. The spool and event index are separate paths.
const nodes = [
  [
    'Console',
    'Frontend',
    'Launch a run over REST. The console subscribes to its WebSocket and reconnects after the last accepted sequence.',
    'FastAPI service',
  ],
  [
    'FastAPI',
    'FastAPI service',
    'The job manager admits one run at a time, records its state in SQLite and starts a supervisor. It writes operator commands to disk and streams indexed records to the browser.',
    'Frontend, supervisor, command spool, observability',
  ],
  [
    'Supervisor',
    'Supervisor',
    'Prepares the corpus, starts torchrun and monitors the group. It records state transitions and writes the final summary.',
    'FastAPI service, TorchElastic, observability',
  ],
  [
    'Command spool',
    'Durable command spool',
    'The service persists fault, stop and checkpoint requests. Rank 0 claims a command at an update boundary and broadcasts it to the group.',
    'FastAPI service, distributed workers',
  ],
  [
    'TorchElastic',
    'TorchElastic',
    'The local elastic agent launches a process per rank. When a worker exits unexpectedly, it replaces the group within the configured restart budget.',
    'Supervisor, distributed workers',
  ],
  [
    'Workers',
    'Distributed workers',
    'Each rank trains its shard of the batch. Multiple ranks synchronize gradients with Gloo on CPU or NCCL on CUDA. Rank 0 coordinates commands and checkpoint publication.',
    'TorchElastic, command spool, checkpoints, observability',
  ],
  [
    'Checkpoints',
    'Checkpoint storage',
    'Rank 0 saves model, optimizer and per-rank state. A manifest publishes committed snapshots. Restarted workers verify the snapshot and can fall back to an older one.',
    'Distributed workers',
  ],
  [
    'Observability',
    'Observability pipeline',
    'Workers publish heartbeats, metrics and events. The supervisor adds lifecycle events. The service indexes complete records for ordered replay and live streaming.',
    'Distributed workers, supervisor, FastAPI service',
  ],
] as const
const lifecycle = [
  [5, 'Worker exits', 'One rank fails. The current group can no longer train together.'],
  [4, 'Group restarts', 'TorchElastic replaces all local ranks in a new generation.'],
  [6, 'State restores', 'The group loads a verified checkpoint and repeats lost steps.'],
  [7, 'Training resumes', 'The first successful update confirms recovery in the event stream.'],
] as const

export function SystemBoard() {
  const { hash } = useLocation()
  const [selected, select] = useState(hash === '#commands' ? 3 : 5)
  const [hover, preview] = useState(-1)
  const stage = useRef<HTMLDivElement>(null)
  const diagram = useRef<{ select: (index: number) => void; destroy: () => void } | null>(null)
  const current = hover < 0 ? selected : hover
  const [, title, description, links] = nodes[current]
  useEffect(() => {
    const el = stage.current!
    const figure = board.mount(
      {
        stage: el,
        svg: el.querySelector('svg'),
        read: {
          set textContent(name: string) {
            preview(nodes.findIndex(([id]) => id === name))
          },
        },
      },
      12,
    )
    diagram.current = figure
    return () => {
      figure.destroy()
      diagram.current = null
    }
  }, [])
  useEffect(() => {
    if (hash === '#commands') {
      select(3)
      diagram.current?.select(3)
    }
    if (hash === '#recovery') {
      select(4)
      diagram.current?.select(4)
    }
    if (hash === '#commands' || hash === '#recovery')
      document.getElementById(hash.slice(1))?.scrollIntoView({ block: 'nearest' })
  }, [hash])
  useEffect(() => {
    if (hover === -1) diagram.current?.select(selected)
  }, [selected, hover])
  function choose(i: number) {
    select(i)
    diagram.current?.select(i)
  }
  function controls(i: number) {
    return {
      onClick: () => choose(i),
      onFocus: () => diagram.current?.select(i),
      onBlur: () => diagram.current?.select(selected),
      onMouseEnter: () => diagram.current?.select(i),
      onMouseLeave: () => diagram.current?.select(selected),
    }
  }
  return (
    <>
      <section className="boardLayout">
        <figure className="board">
          <div className="machine" ref={stage} onClick={() => select(current)}>
            <svg
              viewBox="0 0 400 320"
              role="img"
              aria-label="Selectable circuit board showing the console, service and single-host training paths. Use the component list for keyboard access."
            />
          </div>
          <figcaption>
            Point to a component to trace its connections. Select it to keep it in view.
          </figcaption>
        </figure>
        <section className="inspector" id="commands">
          <h2>System components</h2>
          <div className="parts">
            {nodes.map(([key, name], i) => (
              <button
                key={key}
                {...controls(i)}
                aria-pressed={selected === i}
                className={current === i ? 'lit' : ''}
                aria-controls="component-detail"
              >
                {name}
              </button>
            ))}
          </div>
          <section id="component-detail" aria-live="polite" aria-atomic="true">
            <h3>{title}</h3>
            <p>{description}</p>
            <small>Connected to {links}</small>
          </section>
        </section>
      </section>
      <section className="lifecycle" id="recovery">
        <h2>How a failed worker recovers</h2>
        <ol>
          {lifecycle.map(([socket, heading, body], i) => (
            <li key={heading}>
              <button {...controls(socket)} aria-controls="component-detail">
                <span aria-hidden="true">{i + 1}</span>
                <strong>{heading}</strong>
                <small>{body}</small>
              </button>
            </li>
          ))}
        </ol>
      </section>
    </>
  )
}
