<script setup>
import { computed, onMounted, ref } from 'vue'
import { useRoute, useRouter } from 'vue-router'
import { createJob, frame0Url, loadDemoState, uploadVideo } from '../api/client.js'
import { useJobPolling } from '../composables/useJobPolling.js'
import { segmentInsidePolygon } from '../composables/useLineCoords.js'
import AppBar from '../components/common/AppBar.vue'
import PageFrame from '../components/common/PageFrame.vue'
import StepIndicator from '../components/common/StepIndicator.vue'
import VideoPicker from '../components/upload/VideoPicker.vue'
import CountLineCanvas from '../components/upload/CountLineCanvas.vue'
import SimulationConfig from '../components/upload/SimulationConfig.vue'
import ProcessingProgress from '../components/upload/ProcessingProgress.vue'

const route = useRoute()
const router = useRouter()

const upload = ref(null)
const line = ref({ a: null, b: null })
// Area diabaikan: poligon tertutup dalam piksel video. Klik di frame menggambar garis hitung,
// kecuali setelah "Tambah area" (mode 'area') sampai poligon ditutup.
const areas = ref([])
const draft = ref(null)
const drawMode = ref('line')
const areaError = ref('')
const config = ref({ pattern: 'Tanpa simulasi', level: null, seed: 42 })
const frozenJob = ref(null)

const MIN_AREA_POINTS = 3

const textButton =
  'rounded-[4px] text-[14px] font-semibold underline decoration-[#C8C8C8] underline-offset-4 enabled:cursor-pointer enabled:hover:decoration-ink disabled:font-normal disabled:text-[#A3A3A3] disabled:no-underline focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink'

const { job: polledJob, start: startPolling } = useJobPolling({
  onDone: (job) => router.push({ name: 'result', params: { jobId: job.jobId } }),
  onError: (err) => console.error(err),
})

const job = computed(() => frozenJob.value ?? polledJob.value)
const processing = computed(() => job.value !== null)
const frameSrc = computed(() => (upload.value ? frame0Url(upload.value.uploadId) : null))

const lineComplete = computed(() => Boolean(line.value.a && line.value.b))

const lineInsideArea = computed(
  () => lineComplete.value && areas.value.some((polygon) => segmentInsidePolygon(line.value.a, line.value.b, polygon)),
)

// Pesan tampil langsung; tombol "Proses video" nonaktif selama masih ada pesan.
const errors = computed(() => {
  const list = []
  if (!upload.value) list.push('Pilih berkas video terlebih dahulu.')
  if (!lineComplete.value) list.push('Garis hitung belum digambar.')
  if (lineInsideArea.value) list.push('Garis hitung tidak boleh berada di dalam area yang diabaikan.')
  if (config.value.pattern !== 'Tanpa simulasi' && !config.value.level) list.push('Pilih tingkat kehilangan.')
  return list
})

async function onSelect(file) {
  try {
    upload.value = await uploadVideo(file)
    line.value = { a: null, b: null }
    clearAreas()
  } catch (err) {
    console.error(err)
  }
}

function resetLine() {
  line.value = { a: null, b: null }
  drawMode.value = 'line'
  draft.value = null
}

function startArea() {
  drawMode.value = 'area'
  draft.value = []
  areaError.value = ''
}

function addAreaPoint(p) {
  draft.value = [...draft.value, p]
  areaError.value = ''
}

function closeArea() {
  if (!draft.value || draft.value.length < MIN_AREA_POINTS) {
    areaError.value = 'Area membutuhkan minimal 3 titik.'
    return
  }
  areas.value = [...areas.value, draft.value]
  draft.value = null
  drawMode.value = 'line'
  areaError.value = ''
}

function clearAreas() {
  areas.value = []
  draft.value = null
  drawMode.value = 'line'
  areaError.value = ''
}

async function onSubmit() {
  if (errors.value.length) return
  try {
    const { jobId } = await createJob({
      uploadId: upload.value.uploadId,
      line: line.value,
      ignoreAreas: areas.value,
      simulation: config.value,
    })
    startPolling(jobId)
  } catch (err) {
    console.error(err)
  }
}

// Pemicu screenshot: ?mock=filled (state terisi) dan ?mock=processing (pemrosesan dibekukan).
onMounted(async () => {
  const mode = route.query.mock
  if (!import.meta.env.DEV || (mode !== 'filled' && mode !== 'processing')) return
  const demo = await loadDemoState()
  upload.value = demo.upload
  line.value = demo.line
  areas.value = demo.ignoreAreas
  config.value = demo.config
  if (mode === 'processing') frozenJob.value = demo.job
})
</script>

<template>
  <PageFrame>
    <template #bar><AppBar /></template>

    <div class="grid flex-1 grid-cols-1 lg:grid-cols-[416px_1fr]">
      <aside class="flex flex-col border-rule bg-panel px-6 py-5 lg:border-r">
        <ol :class="{ 'text-muted': processing }">
          <StepIndicator :number="1" title="Berkas video">
            <VideoPicker :upload="upload" :disabled="processing" @select="onSelect" />
          </StepIndicator>

          <StepIndicator :number="2" title="Area diabaikan (opsional)">
            <p class="text-[14px] leading-5">Klik titik di sekeliling bagian yang tidak dihitung, lalu klik titik pertama.</p>
            <div class="mt-2 flex items-baseline gap-5">
              <button
                v-if="drawMode === 'area'"
                type="button"
                :disabled="processing"
                :class="textButton"
                @click="closeArea"
              >
                Selesai
              </button>
              <button v-else type="button" :disabled="processing || !upload" :class="textButton" @click="startArea">
                Tambah area
              </button>
              <button
                type="button"
                :disabled="processing || (!areas.length && !draft)"
                :class="textButton"
                @click="clearAreas"
              >
                Hapus area
              </button>
              <span class="ml-auto text-[13px] text-muted">{{ areas.length }} poligon tersimpan</span>
            </div>
            <p v-if="areaError" class="mt-2 text-[13px] text-error" role="alert">{{ areaError }}</p>
          </StepIndicator>

          <StepIndicator :number="3" title="Garis hitung">
            <p class="text-[14px] leading-5">Klik dua titik pada <em>frame</em>.</p>
            <div class="mt-2 flex items-baseline gap-5">
              <button type="button" :disabled="processing" :class="textButton" @click="resetLine">Gambar ulang</button>
              <span v-if="lineComplete" class="ml-auto text-[13px] text-muted">
                A ({{ line.a.x }}, {{ line.a.y }}) · B ({{ line.b.x }}, {{ line.b.y }}) px
              </span>
            </div>
          </StepIndicator>

          <StepIndicator :number="4" title="Simulasi kehilangan frame">
            <template #title>Simulasi kehilangan <em>frame</em></template>
            <SimulationConfig v-model="config" :disabled="processing" />
          </StepIndicator>
        </ol>

        <div class="mt-auto border-t border-rule pt-4">
          <ProcessingProgress v-if="processing" :job="job" />
          <template v-else>
            <button
              type="button"
              :disabled="errors.length > 0"
              class="h-10 w-full rounded-[4px] bg-ink text-[14px] font-semibold text-white enabled:cursor-pointer enabled:hover:bg-ink/90 disabled:cursor-not-allowed disabled:bg-muted focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink"
              @click="onSubmit"
            >
              Proses video
            </button>
            <ul v-if="errors.length" class="mt-2 space-y-1 text-[13px] text-error" role="alert">
              <li v-for="message in errors" :key="message">{{ message }}</li>
            </ul>
          </template>
        </div>
      </aside>

      <section class="px-6 py-5">
        <h2 class="mb-2 text-[14px] font-semibold"><em>Frame</em> pertama</h2>
        <CountLineCanvas
          v-model="line"
          :src="frameSrc"
          :video-width="upload?.width"
          :video-height="upload?.height"
          :disabled="processing"
          :mode="drawMode"
          :areas="areas"
          :draft="draft"
          @area-point="addAreaPoint"
          @close-draft="closeArea"
        />
      </section>
    </div>
  </PageFrame>
</template>
