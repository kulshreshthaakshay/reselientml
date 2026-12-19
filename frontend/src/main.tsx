import '@astryxdesign/core/reset.css'
import '@astryxdesign/core/astryx.css'
import { Theme } from '@astryxdesign/core/theme'
import { themes } from './astryx-themes'
import '@fontsource/ibm-plex-sans/latin-400.css'
import '@fontsource/ibm-plex-sans/latin-500.css'
import '@fontsource/ibm-plex-sans/latin-600.css'
import '@fontsource/ibm-plex-mono/latin-400.css'
import { StrictMode, lazy, Suspense, useRef, useState } from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Routes, Route, Link, NavLink } from 'react-router'
import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { Activity, KeyRound, X } from 'lucide-react'
import { Button } from '@astryxdesign/core/Button'
import { Access, useRead } from './api'
import { Home, Architecture } from './pages'
import './style.css'

const JobView = lazy(() => import('./job'))
const Training = lazy(() => import('./training').then((m) => ({ default: m.Training })))
const History = lazy(() => import('./history'))

const client = new QueryClient({
  defaultOptions: { queries: { retry: false, staleTime: 2500, gcTime: 120000 } },
})

function App() {
  const [token, save] = useState('')
  const dialog = useRef<HTMLDialogElement>(null)
  const health = useRead<{ status: string }>('/ready', 30000)
  return (
    <Access.Provider value={{ token, edit: () => dialog.current?.showModal() }}>
      <header className="top">
        <section className="wrap topbar">
          <Link to="/" className="logo">
            <img width="27" height="27" src="/mark.svg" alt="" />
            ResilientML
          </Link>
          <nav aria-label="Primary">
            <NavLink to="/training">Training</NavLink>
            <NavLink to="/history">History</NavLink>
            <NavLink to="/architecture">Architecture</NavLink>
          </nav>
          <aside className="actions">
            <small role="status" className={health.isError ? 'warn' : 'quiet'}>
              <Activity size={16} className={health.data && !health.isError ? 'ok' : ''} />
              {health.isPending
                ? 'Connecting'
                : health.isError
                  ? 'API unavailable'
                  : 'Service ready'}
            </small>
            <button
              aria-label="Operator access"
              title="Operator access"
              onClick={() => dialog.current?.showModal()}
              className={token ? 'icon selected' : 'icon'}
            >
              <KeyRound />
            </button>
          </aside>
        </section>
      </header>
      <main className="wrap">
        <Suspense fallback={<p role="status">Loading…</p>}>
          <Routes>
            <Route path="/" element={<Home />} />
            <Route path="/training" element={<Training />} />
            <Route path="/history" element={<History />} />
            <Route path="/architecture" element={<Architecture />} />
            <Route path="/jobs/:id/*" element={<JobView />} />
            <Route
              path="*"
              element={
                <section className="empty">
                  Page unavailable. <Link to="/">Return home</Link>
                </section>
              }
            />
          </Routes>
        </Suspense>
      </main>
      <dialog
        ref={dialog}
        onClose={() => dialog.current?.querySelector('form')?.reset()}
        aria-labelledby="access-title"
      >
        <form
          className="stack"
          onSubmit={(e) => {
            e.preventDefault()
            save(String(new FormData(e.currentTarget).get('token')).trim())
            dialog.current?.close()
          }}
        >
          <header className="between">
            <h2 id="access-title">Operator access</h2>
            <button
              type="button"
              className="icon"
              aria-label="Close"
              onClick={() => dialog.current?.close()}
            >
              <X />
            </button>
          </header>
          <p>
            For protected training actions, enter the service bearer token. It stays in memory until
            you reload this tab.
          </p>
          <label>
            Service token
            <input name="token" type="password" required autoComplete="off" />
          </label>
          <footer className="actions">
            {token && (
              <Button
                label="Clear access"
                variant="secondary"
                onClick={() => {
                  save('')
                  dialog.current?.close()
                }}
              />
            )}
            <Button type="submit" label="Use token" />
          </footer>
        </form>
      </dialog>
    </Access.Provider>
  )
}
createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <Theme theme={themes.neutral} mode="dark">
      <QueryClientProvider client={client}>
        <BrowserRouter>
          <App />
        </BrowserRouter>
      </QueryClientProvider>
    </Theme>
  </StrictMode>,
)
