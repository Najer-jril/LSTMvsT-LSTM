<script setup>
import { computed, ref } from 'vue'
import { useElementWidth } from '../../composables/useElementWidth.js'

const props = defineProps({
  totalFrames: { type: Number, required: true },
  gaps: { type: Array, required: true },
  currentFrame: { type: Number, required: true },
  fps: { type: Number, required: true },
})

const track = ref(null)
const width = useElementWidth(track)

const fmt = (sec) => `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`

// Celah 1 frame tetap terlihat: lebar minimum 1 px.
const rects = computed(() =>
  props.gaps.map((g) => ({
    x: (g.start / props.totalFrames) * width.value,
    width: Math.max(1, (g.length / props.totalFrames) * width.value),
  })),
)

const pct = (frame) => `${(frame / props.totalFrames) * 100}%`

const ticks = computed(() => {
  const lastSec = Math.floor(props.totalFrames / props.fps)
  const list = []
  // Label menit yang terlalu dekat dengan label akhir diratakan kanan ke tiknya agar tidak bertumpuk.
  for (let sec = 0; sec < lastSec; sec += 60) {
    const nearEnd = (lastSec - sec) / lastSec < 0.08
    list.push({ sec, align: sec === 0 ? 'start' : nearEnd ? 'end' : 'center' })
  }
  list.push({ sec: lastSec, align: 'end' })
  return list.map((t) => ({ ...t, label: fmt(t.sec), left: pct(t.sec * props.fps) }))
})

const alignClass = { start: '', center: '-translate-x-1/2', end: '-translate-x-full' }
</script>

<template>
  <div class="mt-3">
    <div class="flex items-baseline gap-4 text-[13px] text-muted">
      <h2 class="text-[14px] font-semibold text-ink">Lini waktu <em>frame</em></h2>
      <span class="flex items-center gap-1.5"><span class="size-2.5 bg-rule" />Diterima</span>
      <span class="flex items-center gap-1.5"><span class="size-2.5 bg-lost" />Hilang</span>
    </div>

    <div ref="track" class="relative mt-1.5">
      <svg class="block h-4 w-full" aria-hidden="true">
        <rect x="0" y="0" width="100%" height="16" fill="var(--color-rule)" />
        <rect v-for="(r, i) in rects" :key="i" :x="r.x" y="0" :width="r.width" height="16" fill="var(--color-lost)" />
      </svg>
      <span class="absolute -top-1 -bottom-1 w-[3px] -translate-x-1/2 bg-ink outline outline-white" :style="{ left: pct(currentFrame) }" />
    </div>

    <div class="relative mt-1 h-4 text-[13px] text-muted">
      <span
        v-for="t in ticks"
        :key="t.sec"
        class="absolute top-0 leading-4"
        :class="alignClass[t.align]"
        :style="{ left: t.left }"
      >
        {{ t.label }}
      </span>
    </div>
  </div>
</template>
