import { useMutation, useQuery, useQueryClient } from '@tanstack/react-query'
import { createContext, useContext } from 'react'
import { restUrl } from './endpoints.ts'
import { type Job, type Resources, finished } from './model.ts'
export const Access = createContext({ token: '', edit: () => {} })
export class ApiError extends Error {
  constructor(
    public status: number,
    message: string,
  ) {
    super(message)
  }
}

export async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
  const response = await fetch(restUrl(path), { ...init, redirect: 'error' })
  const body = await response.json().catch(() => null)
  if (!response.ok || body === null)
    throw new ApiError(response.status, body?.error?.message ?? 'Training service unavailable')
  return body
}
export function useRead<T>(path: string, interval: number | false = false, enabled = true) {
  return useQuery<T>({
    queryKey: [path],
    queryFn: ({ signal }) => request<T>(path, { signal }),
    refetchInterval: interval,
    enabled,
  })
}
export const useResources = () => useRead<Resources>('/system/resources', 15000)
export function useRun(id: string) {
  const path = '/jobs/' + id
  return useQuery({
    queryKey: [path],
    queryFn: ({ signal }) => request<Job>(path, { signal }),
    refetchInterval: (q) => (q.state.data && finished(q.state.data.state) ? false : 10000),
  })
}
export function useWrite<T>(path: string) {
  const { token } = useContext(Access)
  const client = useQueryClient()
  return useMutation({
    retry: false,
    mutationFn: (data?: object) =>
      request<T>(path, {
        method: 'POST',
        headers: {
          ...(token ? { Authorization: 'Bearer ' + token } : {}),
          ...(data ? { 'Content-Type': 'application/json' } : {}),
        },
        body: data ? JSON.stringify(data) : undefined,
      }),
    onSettled: () => {
      // A command changes one job. Retained summaries for other jobs are immutable.
      const jobPath = path.slice(0, path.lastIndexOf('/'))
      void client.invalidateQueries({
        predicate: (q) => {
          const key = String(q.queryKey[0])
          if (path === '/jobs') return key.startsWith('/jobs?') || key === '/system/resources'
          return key === jobPath + '/commands' || (path.endsWith('/stop') && key === jobPath)
        },
      })
    },
  })
}

export function useActive() {
  const resources = useResources()
  const recent = useRead<Job[]>('/jobs?limit=10', 15000, !!resources.data?.busy)
  return {
    resources,
    active: resources.data?.busy ? recent.data?.find((job) => !finished(job.state)) : undefined,
  }
}
