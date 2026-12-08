// Satu-satunya pintu data untuk komponen. Mode mock aktif kecuali VITE_USE_MOCK=false.
export const USE_MOCK = import.meta.env.VITE_USE_MOCK !== 'false'

const MOCK_DELAY = 300

const delay = (ms) => new Promise((resolve) => setTimeout(resolve, ms))

async function mock(load) {
  await delay(MOCK_DELAY)
  return load()
}

async function request(path, options = {}) {
  const res = await fetch(`/api${path}`, options)
  if (!res.ok) throw new Error(`HTTP ${res.status} ${path}`)
  return res.json()
}

const postJson = (path, body) =>
  request(path, { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify(body) })

// Waktu mulai job mock; progres naik 6% per detik sejak createJob, dimulai dari jobMock.progress.
const mockStartedAt = new Map()

export function uploadVideo(file) {
  if (USE_MOCK) return mock(async () => ({ ...(await import('../mocks/upload.js')).uploadMock }))
  const body = new FormData()
  body.append('file', file)
  return request('/uploads', { method: 'POST', body })
}

export function frame0Url(uploadId) {
  if (USE_MOCK) return import.meta.env.VITE_MOCK_FRAME
  return `/api/uploads/${encodeURIComponent(uploadId)}/frame0`
}

export function createJob(payload) {
  if (USE_MOCK) {
    return mock(async () => {
      const { jobMock } = await import('../mocks/job.js')
      mockStartedAt.set(jobMock.jobId, Date.now())
      return { jobId: jobMock.jobId }
    })
  }
  return postJson('/jobs', payload)
}

export function getJob(jobId) {
  if (USE_MOCK) {
    return mock(async () => {
      const { jobMock } = await import('../mocks/job.js')
      const elapsed = Date.now() - (mockStartedAt.get(jobId) ?? Date.now())
      const progress = Math.min(100, jobMock.progress + 6 * Math.floor(elapsed / 1000))
      return { ...jobMock, jobId, progress, status: progress >= 100 ? 'done' : 'running' }
    })
  }
  return request(`/jobs/${encodeURIComponent(jobId)}`)
}

export function getResult(jobId) {
  if (USE_MOCK) return mock(async () => (await import('../mocks/result.js')).resultMock)
  return request(`/jobs/${encodeURIComponent(jobId)}/result`)
}

export function videoUrl(jobId) {
  return `/api/jobs/${encodeURIComponent(jobId)}/video`
}

// Hanya untuk pemicu screenshot (?mock=filled / ?mock=processing) saat pengembangan.
export async function loadDemoState() {
  const [{ uploadMock, lineMock, ignoreAreasMock, configMock }, { jobMock }] = await Promise.all([
    import('../mocks/upload.js'),
    import('../mocks/job.js'),
  ])
  return { upload: uploadMock, line: lineMock, ignoreAreas: ignoreAreasMock, config: configMock, job: jobMock }
}

// ---- Demo validasi UA-DETRAC dan laporan hasil (brief §8) ----
export function getDemoOptions() {
  return request('/demo/options')
}

export function createDemoJob(payload) {
  return postJson('/demo/jobs', payload)
}

export function reportUrl(name) {
  return `/api/reports/${encodeURIComponent(name)}`
}
