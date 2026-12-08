<script setup>
import { computed, onMounted, ref } from 'vue'
import { createDemoJob, getDemoOptions, getResult, videoUrl } from '../api/client.js'
import { useJobPolling } from '../composables/useJobPolling.js'
import AppBar from '../components/common/AppBar.vue'
import PageFrame from '../components/common/PageFrame.vue'
import ProcessingProgress from '../components/upload/ProcessingProgress.vue'
import VideoPlayer from '../components/result/VideoPlayer.vue'
import CountComparison from '../components/result/CountComparison.vue'
import GapSummary from '../components/result/GapSummary.vue'

// Demo dua panel pada sekuens validasi UA-DETRAC (brief §8): deteksi tersimpan, metrik terhadap GT.
const PATTERN = { none: 'Tanpa simulasi', uniform: 'Seragam', random: 'Acak', ge: 'Berkelompok (GE)' }
const LEVEL = { light: 'Ringan', medium: 'Sedang', heavy: 'Berat' }

const opts = ref(null)
const form = ref({ seq: '', pattern: 'ge', level: 'heavy', seed: 0, left: 'default', right: 'kf' })
const jobId = ref(null)
const result = ref(null)
const error = ref('')

const { job, start } = useJobPolling({
  onDone: async (j) => {
    result.value = await getResult(j.jobId)
    jobId.value = j.jobId
  },
  onError: (e) => (error.value = e.message),
})

onMounted(async () => {
  opts.value = await getDemoOptions()
  form.value.seq = opts.value.sequences[0]
  const pair = opts.value.defaultPairs[0]
  if (pair) [form.value.left, form.value.right] = pair
})

const needsLevel = computed(() => form.value.pattern !== 'none')
const needsSeed = computed(() => !['none', 'uniform'].includes(form.value.pattern))
const busy = computed(() => job.value && !['done', 'failed'].includes(job.value.status))

async function run() {
  error.value = ''
  result.value = null
  jobId.value = null
  try {
    const { jobId: id } = await createDemoJob({ ...form.value, level: needsLevel.value ? form.value.level : null })
    start(id)
  } catch (e) {
    error.value = e.message
  }
}

const rows = computed(() => {
  if (!result.value) return []
  const m = result.value.metrics
  const f = (v, d = 0) => (v == null ? '–' : Number(v).toFixed(d))
  const sign = (v) => (v > 0 ? '+' : '') + f(v)
  return [
    ['IDF1', f(m.left.IDF1, 3), f(m.right.IDF1, 3)],
    ['IDSW (pergantian ID)', f(m.left.IDSW), f(m.right.IDSW)],
    ['Frag', f(m.left.Frag), f(m.right.Frag)],
    ['Ĉ / C', `${m.left.C_hat} / ${m.left.C}`, `${m.right.C_hat} / ${m.right.C}`],
    ['ΔC utama (proposal)', sign(m.left.dC), sign(m.right.dC)],
    ['ΔC sensitivitas: hitungan tertunda', sign(m.left.dC_deferred), sign(m.right.dC_deferred)],
    ['Hitungan dipicu isian (tidak tersambung)', `${m.left.n_count_fill} (${m.left.n_count_fill_never_reconnected})`, `${m.right.n_count_fill} (${m.right.n_count_fill_never_reconnected})`],
  ]
})
const sel = 'h-8 rounded-[4px] border border-[#C8C8C8] bg-white px-2 text-[14px]'
</script>

<template>
  <PageFrame>
    <template #bar><AppBar /></template>
    <main class="px-6 pt-3 pb-6">
      <div class="flex items-baseline gap-3">
        <h1 class="text-[17px] font-semibold">Demo dua panel: sekuens validasi UA-DETRAC</h1>
        <span class="rounded-full border border-rule px-2 text-[12px] font-semibold text-muted">Validasi — hasil awal</span>
      </div>
      <p class="mt-1 text-[13px] text-muted">Deteksi YOLO26n tersimpan, mask kehilangan dari simulator, metrik terhadap ground truth (TrackEval, IoU 0,5, hanya frame yang diterima). Angka sama dengan evaluasi RM2.</p>

      <form v-if="opts" class="mt-3 flex flex-wrap items-end gap-3" @submit.prevent="run">
        <label class="text-[13px] text-muted">Sekuens<br />
          <select v-model="form.seq" :class="sel"><option v-for="s in opts.sequences" :key="s" :value="s">{{ s }}</option></select>
        </label>
        <label class="text-[13px] text-muted">Pola<br />
          <select v-model="form.pattern" :class="sel"><option v-for="p in opts.patterns" :key="p" :value="p">{{ PATTERN[p] }}</option></select>
        </label>
        <label v-if="needsLevel" class="text-[13px] text-muted">Tingkat<br />
          <select v-model="form.level" :class="sel"><option v-for="l in opts.levels" :key="l" :value="l">{{ LEVEL[l] }}</option></select>
        </label>
        <label v-if="needsSeed" class="text-[13px] text-muted">Seed mask<br />
          <select v-model.number="form.seed" :class="sel"><option v-for="s in opts.seeds" :key="s" :value="s">{{ s }}</option></select>
        </label>
        <label class="text-[13px] text-muted">Panel kiri<br />
          <select v-model="form.left" :class="sel"><option v-for="c in opts.configs" :key="c" :value="c">{{ opts.names[c] }}</option></select>
        </label>
        <label class="text-[13px] text-muted">Panel kanan<br />
          <select v-model="form.right" :class="sel"><option v-for="c in opts.configs" :key="c" :value="c">{{ opts.names[c] }}</option></select>
        </label>
        <button type="submit" :disabled="busy" class="h-8 rounded-[4px] bg-ink px-4 text-[14px] font-semibold text-white disabled:bg-muted">Tampilkan</button>
      </form>

      <p v-if="error" class="mt-3 text-[14px] text-error">{{ error }}</p>
      <div v-if="busy" class="mt-4 max-w-[520px]"><ProcessingProgress :job="job" /></div>

      <template v-if="result">
        <div class="mt-4">
          <VideoPlayer :src="videoUrl(jobId)" :total-frames="result.totalFrames" :gaps="result.gaps" :fps="result.file.fps" />
        </div>
        <div class="mt-4 grid grid-cols-1 gap-4 lg:grid-cols-[7fr_5fr]">
          <section class="rounded-[6px] border border-rule px-5 py-4">
            <h2 class="text-[15px] font-semibold">Metrik per panel</h2>
            <table class="mt-2 w-full text-[14px]">
              <thead><tr class="text-left text-muted"><th class="py-1 font-normal" /><th class="py-1 font-semibold">{{ result.models.left }}</th><th class="py-1 font-semibold">{{ result.models.right }}</th></tr></thead>
              <tbody><tr v-for="r in rows" :key="r[0]" class="border-t border-rule"><td class="py-1 text-muted">{{ r[0] }}</td><td class="py-1">{{ r[1] }}</td><td class="py-1">{{ r[2] }}</td></tr></tbody>
            </table>
            <p class="mt-2 text-[12px] text-muted">ΔC = Ĉ − C. Varian hitungan tertunda (usulan audit TD-005) adalah analisis sensitivitas dan tidak masuk uji statistik.</p>
          </section>
          <CountComparison :counts="result.counts" :labels="{ left: result.models.left, right: result.models.right }" :ground-truth="result.C" />
        </div>
        <div class="mt-4"><GapSummary :summary="result.summary" /></div>
      </template>
    </main>
  </PageFrame>
</template>
