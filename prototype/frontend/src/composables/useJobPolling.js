import { onBeforeUnmount, ref } from 'vue'
import { getJob } from '../api/client.js'

// Memanggil getJob berkala sampai status "done" atau "failed".
export function useJobPolling({ interval = 1000, onDone, onError } = {}) {
  const job = ref(null)
  let timer = null
  let active = false

  async function tick(jobId) {
    try {
      job.value = await getJob(jobId)
    } catch (err) {
      stop()
      onError?.(err)
      return
    }
    if (!active) return
    if (job.value.status === 'done') {
      stop()
      onDone?.(job.value)
    } else if (job.value.status === 'failed') {
      stop()
      onError?.(new Error(`Job ${jobId} gagal`))
    } else {
      timer = setTimeout(() => tick(jobId), interval)
    }
  }

  function start(jobId) {
    stop()
    active = true
    tick(jobId)
  }

  function stop() {
    active = false
    clearTimeout(timer)
    timer = null
  }

  onBeforeUnmount(stop)

  return { job, start, stop }
}
