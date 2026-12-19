import {
  LineChart,
  Line,
  CartesianGrid,
  XAxis,
  YAxis,
  Tooltip,
  ResponsiveContainer,
} from 'recharts'
import { useParam } from './shared'
import { type Metric, number } from './model.ts'

const measures = {
  loss: 'Loss',
  tokens_per_second: 'Tokens/s',
  step_seconds: 'Step time (s)',
  lr: 'Learning rate',
}
type Measure = keyof typeof measures
export default function Trace({ rows, ended }: { rows: Metric[]; ended: boolean }) {
  const [choice, set] = useParam('metric', 'loss')
  const key = Object.hasOwn(measures, choice) ? (choice as Measure) : 'loss'
  const gens = [...new Set(rows.map((r) => r.generation))]
  const plotted = rows.map((r, i) => ({
    i,
    step: r.global_step,
    generation: r.generation,
    ['g' + r.generation]: r[key],
  }))
  return (
    <>
      <header className="between">
        <h2>Rank 0</h2>
        <nav className="switches" aria-label="Chart metric">
          {Object.entries(measures).map(([k, v]) => (
            <button key={k} aria-pressed={k === key} onClick={() => set(k)}>
              {v}
            </button>
          ))}
        </nav>
      </header>
      <section className="trace">
        {!rows.length ? (
          <p className="empty">
            {ended ? 'No rank 0 samples recorded.' : 'Waiting for the first optimizer update.'}
          </p>
        ) : (
          <ResponsiveContainer width="100%" height="100%">
            <LineChart data={plotted} margin={{ top: 24, right: 14, left: 0, bottom: 8 }}>
              <CartesianGrid stroke="var(--line)" vertical={false} />
              <XAxis
                dataKey="i"
                tickFormatter={(i) => String(plotted[i]?.step ?? '')}
                tickLine={false}
                axisLine={false}
                minTickGap={40}
                tickMargin={12}
              />
              <YAxis
                domain={['auto', 'auto']}
                tickFormatter={(v) => Number(v.toPrecision(4)).toString()}
                tickLine={false}
                axisLine={false}
                width={72}
              />
              <Tooltip
                contentStyle={{ background: 'var(--raised)', borderColor: 'var(--edge)' }}
                labelFormatter={(i) => 'Step ' + plotted[Number(i)]?.step}
                formatter={(v) =>
                  number(Number(v), key === 'lr' ? 7 : key === 'tokens_per_second' ? 0 : 5)
                }
              />
              {gens.map((g, i) => (
                <Line
                  key={g}
                  name={'Generation ' + g}
                  dataKey={'g' + g}
                  stroke={i === gens.length - 1 ? 'var(--accent)' : 'var(--sub)'}
                  strokeWidth={2}
                  dot={rows.length < 25}
                  isAnimationActive={false}
                />
              ))}
            </LineChart>
          </ResponsiveContainer>
        )}
      </section>
      <small>
        Optimizer steps in recorded order.{' '}
        {gens.length > 1 ? 'A new line starts after each restart.' : ''}
      </small>
    </>
  )
}
