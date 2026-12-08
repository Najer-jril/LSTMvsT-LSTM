<script setup>
import { ref } from 'vue'
import FrameTimeline from './FrameTimeline.vue'

// Video dua panel hasil render backend (proposal §3.4.1) + lini waktu frame yang mengikuti playhead.
const props = defineProps({
  src: { type: String, required: true },
  totalFrames: { type: Number, required: true },
  gaps: { type: Array, required: true },
  fps: { type: Number, required: true },
})

const video = ref(null)
const currentFrame = ref(0)
const onTime = () => {
  currentFrame.value = Math.min(props.totalFrames - 1, Math.floor((video.value?.currentTime ?? 0) * props.fps))
}
</script>

<template>
  <section>
    <video
      ref="video"
      :src="src"
      controls
      preload="auto"
      class="block w-full rounded-[4px] bg-black"
      @timeupdate="onTime"
      @seeked="onTime"
    />
    <div class="mt-2 flex flex-wrap items-center gap-5 text-[13px] text-muted">
      <span class="flex items-center gap-2">
        <svg width="24" height="8" aria-hidden="true"><line x1="0" y1="4" x2="24" y2="4" stroke="currentColor" stroke-width="2" /></svg>
        Trajektori hasil deteksi
      </span>
      <span class="flex items-center gap-2">
        <svg width="24" height="8" aria-hidden="true"><line x1="0" y1="4" x2="24" y2="4" stroke="currentColor" stroke-width="2" stroke-dasharray="5 4" /></svg>
        Posisi isian celah
      </span>
      <span>Frame hilang: kedua panel menahan frame terakhir yang diterima dan diberi label FRAME HILANG.</span>
    </div>
    <FrameTimeline :total-frames="totalFrames" :gaps="gaps" :current-frame="currentFrame" :fps="fps" />
  </section>
</template>
