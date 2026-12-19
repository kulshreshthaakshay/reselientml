import { useContext } from 'react'
import { Button } from '@astryxdesign/core/Button'
import { Selector } from '@astryxdesign/core/Selector'
import { useSearchParams } from 'react-router'
import { Access, ApiError } from './api'
import { label } from './model.ts'

export function State({ state }: { state: string }) {
  const tone = (
    {
      RUNNING: 'ok',
      COMPLETED: 'ok',
      FAILED: 'bad',
      RECOVERING: 'selected',
      STOPPING: 'warn',
      STARTING: 'quiet',
      TRAINING: 'ok',
    } as Record<string, string>
  )[state]
  return <strong className={tone ?? 'quiet'}>{label(state)}</strong>
}
export function Problem({ error }: { error: Error | null }) {
  const access = useContext(Access)
  if (!error) return null
  return (
    <p className="warn" role="alert">
      {error.message}{' '}
      {error instanceof ApiError && error.status === 401 && (
        <button className="link" onClick={access.edit}>
          Operator access
        </button>
      )}
    </p>
  )
}
export function Choice({
  title,
  value,
  items,
  onChange,
}: {
  title: string
  value: string
  items: [string, string][]
  onChange: (key: string) => void
}) {
  return (
    <Selector
      label={title}
      options={items.map(([value, label]) => ({ value, label }))}
      value={value}
      onChange={(v) => {
        if (v) onChange(v)
      }}
    />
  )
}
export function useParam(key: string, fallback: string) {
  const [params, set] = useSearchParams()
  return [
    params.get(key) ?? fallback,
    (v: string) => {
      set(
        (prev) => {
          prev.set(key, v)
          return prev
        },
        { replace: true },
      )
    },
  ] as const
}
export function usePage(key = 'page', size = 20) {
  const [param, change] = useParam(key, '1')
  const n = Math.max(1, Math.min(500000, Number.parseInt(param, 10) || 1))
  return {
    qs: '?offset=' + (n - 1) * size + '&limit=' + size,
    buttons: (length: number) =>
      n > 1 || length === size ? (
        <footer className="actions pager">
          <Button
            variant="secondary"
            size="sm"
            isDisabled={n === 1}
            label="Previous"
            onClick={() => change(String(n - 1))}
          />
          Page {n}
          <Button
            size="sm"
            variant="secondary"
            label="Next"
            isDisabled={length < size}
            onClick={() => change(String(n + 1))}
          />
        </footer>
      ) : null,
  }
}
export function stamp(iso: string) {
  return new Date(iso).toISOString().slice(0, 19).replace('T', ' ')
}
