import test from 'node:test'
import assert from 'node:assert/strict'
import { jobStreamUrl, normalizeApiUrl, restUrl } from '../src/endpoints.ts'

const id = 'a'.repeat(32)
const pages = 'https://reselientml.pages.dev'
const local = 'http://127.0.0.1:5173'

test('an unset or blank API URL keeps relative REST and same-origin sockets', () => {
  for (const value of [undefined, '', '  ']) {
    const base = normalizeApiUrl(value)
    assert.equal(restUrl('/ready', base), '/api/v1/ready')
    assert.equal(
      jobStreamUrl(id, 0, base, local).href,
      `ws://127.0.0.1:5173/ws/v1/jobs/${id}?after=0`,
    )
    assert.equal(
      jobStreamUrl(id, 9, base, pages).href,
      `wss://reselientml.pages.dev/ws/v1/jobs/${id}?after=9`,
    )
  }
})

test('deployed REST requests retain filters and use the backend exactly once', () => {
  const base = normalizeApiUrl(' https://training.example.org/// ')
  assert.equal(
    restUrl('/jobs?offset=20&limit=10', base),
    'https://training.example.org/api/v1/jobs?offset=20&limit=10',
  )
  assert.equal(
    restUrl(`/jobs/${id}/checkpoint`, base),
    `https://training.example.org/api/v1/jobs/${id}/checkpoint`,
  )
})

test('stream connections and reconnects use the API scheme, host, port and current cursor', () => {
  const base = normalizeApiUrl('https://training.example.org:8443/service/')
  assert.equal(restUrl('/ready', base), 'https://training.example.org:8443/service/api/v1/ready')
  for (const after of [0, 42]) {
    assert.equal(
      jobStreamUrl(id, after, base, local).href,
      `wss://training.example.org:8443/service/ws/v1/jobs/${id}?after=${after}`,
    )
  }
  const http = normalizeApiUrl('http://localhost:8000')
  assert.equal(
    jobStreamUrl(id, 1, http, pages).href,
    `ws://localhost:8000/ws/v1/jobs/${id}?after=1`,
  )
})

test('invalid settings fail without disclosing the supplied value', () => {
  for (const value of [
    '/relative',
    '//example.org',
    'wss://example.org',
    'https://',
    'https:///host',
    'https://example.org:bad',
    'https://user:secret@example.org',
    'https://example.org/?token=secret',
    'https://example.org/#secret',
    'https://example.org/api/v1/',
    'https://example.org/ws/v1/jobs',
  ]) {
    assert.throws(
      () => normalizeApiUrl(value),
      (error: Error) => error.message.startsWith('VITE_API_URL') && !error.message.includes(value),
    )
  }
})
