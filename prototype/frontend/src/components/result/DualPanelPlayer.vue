<script setup>
import { computed } from 'vue'
import TrackerPanel from './TrackerPanel.vue'

const props = defineProps({
  result: { type: Object, required: true },
  src: { type: String, required: true },
})

const position = computed(() => `${(props.result.playback.currentFrame / props.result.totalFrames) * 100}%`)
const common = computed(() => ({
  src: props.src,
  videoWidth: props.result.file.width,
  videoHeight: props.result.file.height,
  countLine: props.result.overlay.countLine,
  areas: props.result.config.ignoreAreas ?? [],
  inGap: props.result.playback.inGap,
}))
</script>

<template>
  <section>
    <div class="grid grid-cols-1 gap-4 md:grid-cols-2">
      <TrackerPanel
        v-bind="common"
        title="ByteTrack bawaan"
        tone="bawaan"
        :tracks="result.overlay.baseline"
        :count="result.counts.baseline"
      />
      <TrackerPanel
        v-bind="common"
        title="ByteTrack + penyambungan"
        subtitle="Model: LSTM/T-LSTM (model terpilih)"
        tone="lstm"
        :tracks="result.overlay.lstm"
        :count="result.counts.lstm"
      />
    </div>

    <div class="mt-2 flex items-center gap-4">
      <button
        type="button"
        aria-label="Putar"
        class="flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-[4px] border border-[#C8C8C8] hover:bg-panel focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink"
      >
        <svg width="12" height="12" viewBox="0 0 12 12" aria-hidden="true"><path d="M2 1 L11 6 L2 11 Z" fill="var(--color-ink)" /></svg>
      </button>
      <div class="relative h-1 flex-1 rounded-full bg-rule">
        <div class="absolute inset-y-0 left-0 rounded-full bg-ink" :style="{ width: position }" />
        <div class="absolute top-1/2 size-3 -translate-1/2 rounded-full border-2 border-ink bg-white" :style="{ left: position }" />
      </div>
      <span class="shrink-0 text-[14px]">{{ result.playback.current }} / {{ result.playback.duration }}</span>
      <span class="flex shrink-0 items-center gap-2 pl-2 text-[13px] text-muted">
        <svg width="24" height="8" aria-hidden="true"><line x1="0" y1="4" x2="24" y2="4" stroke="currentColor" stroke-width="2" /></svg>
        Trajektori hasil deteksi
      </span>
      <span class="flex shrink-0 items-center gap-2 text-[13px] text-muted">
        <svg width="24" height="8" aria-hidden="true"><line x1="0" y1="4" x2="24" y2="4" stroke="currentColor" stroke-width="2" stroke-dasharray="5 4" /></svg>
        Posisi isian celah
      </span>
    </div>

    <slot />
  </section>
</template>
