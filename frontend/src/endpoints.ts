declare const __API_BASE__: string

// Run at build time so a bad deployment setting fails before publishing the console.
export function normalizeApiUrl(value?: string): string {
  const raw = value?.trim()
  if (!raw) return ''
  const invalid = new Error(
    'VITE_API_URL must be an absolute HTTP(S) base URL without credentials, query, fragment or API route',
  )
  if (!/^https?:\/\/[^/]/i.test(raw) || /[\\?#\s]/.test(raw) || !URL.canParse(raw)) throw invalid
  const url = new URL(raw)
  const prefix = url.pathname.replace(/\/+$/, '')
  if (url.username || url.password || /\/(api|ws)\/v1(?:\/|$)/.test(prefix)) throw invalid
  return url.origin + prefix
}

export function restUrl(path: string, base = __API_BASE__) {
  return base + '/api/v1' + path
}

export function jobStreamUrl(
  id: string,
  after: number,
  base = __API_BASE__,
  origin = location.origin,
) {
  const url = new URL(base + '/ws/v1/jobs/' + encodeURIComponent(id), origin)
  url.protocol = url.protocol === 'https:' ? 'wss:' : 'ws:'
  url.searchParams.set('after', String(after))
  return url
}
