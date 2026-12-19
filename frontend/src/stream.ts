import { useEffect, useState } from 'react'
import { useQueryClient } from '@tanstack/react-query'
import { applyFrame, emptyFeed, snapshot } from './feed.ts'
import { finished, type Job } from './model.ts'

export function useStream(id: string) {
  const client = useQueryClient()
  const [view, setView] = useState(() => ({ feed: emptyFeed(), status: 'Connecting' }))
  useEffect(() => {
    const feed = emptyFeed()
    let stopped = false,
      socket: WebSocket | undefined,
      retry = 0,
      timer = 0,
      dirty = false,
      refresh = false,
      checkpoint = false
    let last = Date.now(),
      status = 'Connecting',
      reset = false
    const path = '/jobs/' + id
    function flush() {
      if (stopped) return
      setView({ feed: snapshot(feed), status })
      const newlyFinished =
        feed.terminal && !finished(client.getQueryData<Job>([path])?.state ?? '')
      if (feed.terminal && feed.job) client.setQueryData([path], feed.job)
      if (newlyFinished || (!feed.terminal && (refresh || checkpoint))) {
        void client.invalidateQueries({
          predicate: (q) => {
            const key = String(q.queryKey[0])
            return newlyFinished
              ? key.startsWith(path + '/') ||
                  key.startsWith('/jobs?') ||
                  key === '/system/resources'
              : (refresh && key === path + '/commands') ||
                  (checkpoint && key === path + '/checkpoints')
          },
        })
      }
      dirty = false
      refresh = false
      checkpoint = false
    }
    function connect() {
      if (stopped) return
      last = Date.now()
      const url = new URL('/ws/v1/jobs/' + id, location.href)
      url.protocol = location.protocol === 'https:' ? 'wss:' : 'ws:'
      url.searchParams.set('after', String(feed.cursor))
      const ws = (socket = new WebSocket(url))
      let invalid = false
      ws.onmessage = (ev) => {
        if (stopped || invalid || ws !== socket || feed.terminal) return
        try {
          const type = applyFrame(feed, id, JSON.parse(ev.data))
          last = Date.now()
          if (type !== 'SNAPSHOT') retry = 0
          status = feed.terminal
            ? 'Recorded'
            : feed.cursor < feed.latest
              ? 'Replaying'
              : 'Connected'
          // A reconnect can replay checkpoint and command events before the last frame.
          if (type !== 'SNAPSHOT' && type !== 'HEARTBEAT' && feed.cursor === feed.latest) {
            checkpoint = refresh = true
          }
          if (feed.cursor >= feed.latest) {
            refresh ||= !!type && /REQUESTED|INJECTED|RECOVERY_COMPLETED/.test(type)
            checkpoint ||= !!type && /CHECKPOINT_(COMMITTED|RESTORED)/.test(type)
          }
          dirty = true
          if (feed.terminal) flush()
        } catch {
          invalid = true
          status = 'Resynchronizing'
          dirty = true
          ws.close(4000)
        }
      }
      ws.onclose = (ev) => {
        if (stopped || feed.terminal) return
        if (ev.code === 1008) {
          if (reset || !feed.cursor) {
            status = 'Stream denied'
            flush()
            return
          }
          Object.assign(feed, emptyFeed())
          reset = true
        }
        status = 'Reconnecting'
        flush()
        timer = window.setTimeout(
          connect,
          Math.min(30000, 1000 * 2 ** Math.min(retry++, 5)) * (0.8 + Math.random() * 0.2),
        )
      }
    }
    timer = window.setTimeout(connect, 0)
    const tick = window.setInterval(() => {
      if (feed.terminal) return
      if (socket?.readyState === WebSocket.OPEN && Date.now() - last > 5000) {
        status = 'Stale'
        dirty = true
        if (Date.now() - last > 10000) socket.close()
      }
      if (dirty) flush()
    }, 250)
    return () => {
      stopped = true
      clearInterval(tick)
      clearTimeout(timer)
      socket?.close()
    }
  }, [id, client])
  return view
}
