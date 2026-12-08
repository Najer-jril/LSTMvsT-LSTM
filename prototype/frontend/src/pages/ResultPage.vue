<script setup>
import { ref, watch } from 'vue'
import { getResult, videoUrl } from '../api/client.js'
import AppBar from '../components/common/AppBar.vue'
import PageFrame from '../components/common/PageFrame.vue'
import VideoPlayer from '../components/result/VideoPlayer.vue'
import CountComparison from '../components/result/CountComparison.vue'
import GapSummary from '../components/result/GapSummary.vue'

const props = defineProps({
  jobId: { type: String, required: true },
})

const result = ref(null)

watch(
  () => props.jobId,
  async (jobId) => {
    result.value = null
    try {
      result.value = await getResult(jobId)
    } catch (err) {
      console.error(err)
    }
  },
  { immediate: true },
)
</script>

<template>
  <PageFrame>
    <template #bar>
      <AppBar>
        <RouterLink
          :to="{ name: 'upload' }"
          class="flex h-8 shrink-0 items-center rounded-[4px] border border-[#C8C8C8] px-3 text-[14px] hover:bg-panel focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink"
        >
          Unggah video lain
        </RouterLink>
      </AppBar>
    </template>

    <main v-if="result" class="px-6 pt-3 pb-4">
      <p class="text-[14px] text-muted">
        Berkas <span class="text-ink">{{ result.file.name }}</span>
        · Pola <span class="text-ink">{{ result.config.pattern }}</span>
        · Tingkat <span class="text-ink">{{ result.config.level ?? '–' }}</span>
        · <em>Seed</em> <span class="text-ink">{{ result.config.seed }}</span>
        · Area diabaikan <span class="text-ink">{{ result.config.ignoreAreas?.length ?? 0 }} poligon</span>
      </p>

      <div class="mt-2">
        <VideoPlayer :src="videoUrl(jobId)" :total-frames="result.totalFrames" :gaps="result.gaps" :fps="result.file.fps" />
      </div>

      <div class="mt-3 grid grid-cols-1 gap-4 lg:grid-cols-[5fr_7fr]">
        <CountComparison :counts="result.counts" :labels="{ left: result.models.left, right: 'ByteTrack + ' + result.models.right }" />
        <GapSummary :summary="result.summary" />
      </div>
    </main>
  </PageFrame>
</template>
