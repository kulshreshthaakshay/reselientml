import { existsSync, readFileSync } from 'node:fs'
import { createRequire } from 'node:module'
import { resolve } from 'node:path'
import { defineConfig, loadEnv } from 'vite'
import react from '@vitejs/plugin-react'
import { normalizeApiUrl } from './src/endpoints.ts'

// Expose only step counts, never the YAML or its local paths, to the browser.
const yaml = createRequire(import.meta.url)('js-yaml')
function profileSteps(profile: string) {
  const file = resolve(process.env.RML_CONFIGS ?? '../configs', profile + '.yaml')
  if (!existsSync(file)) return null
  const n = yaml.load(readFileSync(file, 'utf8'))?.training?.max_steps
  return Number.isSafeInteger(n) && n > 0 ? n : null
}

const target = process.env.RML_API ?? 'http://127.0.0.1:8000'
export default defineConfig(({ mode }) => ({
  define: {
    __API_BASE__: JSON.stringify(
      normalizeApiUrl(loadEnv(mode, process.cwd(), 'VITE_API_URL').VITE_API_URL),
    ),
    __PROFILE_STEPS__: JSON.stringify({
      quick: profileSteps('quick'),
      cpu_demo: profileSteps('cpu_demo'),
    }),
  },
  plugins: [react()],
  build: {
    rolldownOptions: {
      output: {
        codeSplitting: {
          groups: [{ name: 'react', test: /node_modules\/(react|react-dom|scheduler)\// }],
        },
      },
    },
  },
  server: { host: '127.0.0.1', proxy: { '/api/v1': { target }, '/ws/v1': { target, ws: true } } },
}))
