import { useEffect, useState, useRef } from 'react'
import { Link } from 'react-router'
import { ArrowRight, Server, Workflow, RotateCcw, Unplug } from 'lucide-react'
import { useActive } from './api'
import { SystemBoard } from './architecture'
import { figure } from './bays.js'

function Rack() {
  const stage = useRef<HTMLElement>(null)
  const [rank, choose] = useState(-1)
  const draw = useRef<{ select: (i: number) => void; destroy: () => void } | null>(null)
  useEffect(() => {
    const el = stage.current!
    draw.current = figure.mount(
      {
        stage: el,
        svg: el.querySelector('svg'),
        read: {
          set textContent(value: string) {
            choose(value === 'rest' ? -1 : Number(value.slice(-1)))
          },
        },
      },
      21,
    )
    return () => draw.current?.destroy()
  }, [])
  return (
    <figure className="rack">
      <section ref={stage} className="machine" aria-label="Two-worker example">
        <svg
          viewBox="0 0 400 320"
          role="img"
          aria-label="Two server trays sharing a single chassis"
        />
      </section>
      <figcaption>
        {[0, 1].map((i) => (
          <button
            key={i}
            className={'bay rank' + i + (rank === i ? ' active' : '')}
            onFocus={() => draw.current?.select(i)}
            onBlur={() => draw.current?.select(-1)}
            onMouseEnter={() => draw.current?.select(i)}
            onMouseLeave={() => draw.current?.select(-1)}
            onClick={() => draw.current?.select(i)}
          >
            Rank {i}
          </button>
        ))}
        <small aria-live="polite">
          {rank === 0
            ? 'Rank 0 writes the checkpoint'
            : rank === 1
              ? 'Rank 1 contributes its worker state'
              : 'Two workers on one host'}
        </small>
      </figcaption>
    </figure>
  )
}
export function Home() {
  const { active } = useActive()
  return (
    <article className="home">
      <section className="hero">
        <header>
          <h1>
            Distributed training. <span>Engineered for failure.</span>
          </h1>
          <p>
            Run real distributed Transformer training, inject a worker failure and watch the group
            recover automatically from a checkpoint.
          </p>
          <nav className="actions" aria-label="Start training">
            <Link className="primary" to="/training">
              Launch experiment
              <ArrowRight />
            </Link>
            {active ? (
              <Link className="secondary" to={'/jobs/' + active.id}>
                Watch current run
              </Link>
            ) : (
              <Link className="secondary" to="/training?guide=1">
                Guided demo
              </Link>
            )}
          </nav>
        </header>
        <Rack />
      </section>
      <ul className="tech" aria-label="Technology stack">
        {['PyTorch DDP', 'TorchElastic', 'Gloo / NCCL', 'FastAPI', 'WebSockets', 'React'].map(
          (item) => (
            <li key={item}>{item}</li>
          ),
        )}
      </ul>
      <section className="observations" aria-labelledby="observations">
        <header>
          <h2 id="observations">Historical recovery results</h2>
          <small>Two recorded 300-step runs in December 2026</small>
        </header>
        <div className="observedRuns">
          {[
            ['2 CPU workers / Gloo', '3.010 s', '34', '25', '9', 'e42c5ab3'],
            ['1 GPU / RTX 4050', '3.603 s', '153', '150', '3', '740b7220'],
          ].map(([setup, latency, failure, restore, repeated, id]) => (
            <section key={id} aria-label={setup}>
              <h3>{setup}</h3>
              <dl>
                {[
                  ['Time to resume', latency],
                  ['Failed at', failure],
                  ['Restored at', restore],
                  ['Steps repeated', repeated],
                  ['Run', id],
                ].map(([k, v]) => (
                  <div key={k}>
                    <dt>{k}</dt>
                    <dd>{v}</dd>
                  </div>
                ))}
              </dl>
            </section>
          ))}
        </div>
        <small>
          Measured from the worker failure to the first successful update after restart. Timings
          vary by host.
        </small>
      </section>
      <section className="steps" aria-label="How it works">
        <Link to="/training?guide=1">
          <Server />
          <h2>Start a run</h2>
          <p>Train a Transformer on Tiny Shakespeare with two CPU workers using Gloo.</p>
        </Link>
        <Link to="/architecture#commands">
          <Unplug />
          <h2>Inject a fault</h2>
          <p>Crash a worker, delay a rank or interrupt a checkpoint at a training boundary.</p>
        </Link>
        <Link to="/architecture#recovery">
          <RotateCcw />
          <h2>Trace recovery</h2>
          <p>See which checkpoint survived and how many steps the group repeated.</p>
        </Link>
      </section>
      <footer className="between">
        <Link to="/architecture">
          <Workflow />
          System architecture
        </Link>
        <a href="https://github.com/kulshreshthaakshay/reselientml">GitHub repository</a>
      </footer>
    </article>
  )
}

export function Architecture() {
  return (
    <article className="page">
      <header className="intro between">
        <section>
          <h1>System architecture</h1>
          <p>
            One training host runs the service, supervisor and worker processes. The browser
            connects over HTTP and WebSockets.
          </p>
        </section>
        <Link to="/training" className="secondary">
          Open training
          <ArrowRight />
        </Link>
      </header>
      <SystemBoard />
    </article>
  )
}
