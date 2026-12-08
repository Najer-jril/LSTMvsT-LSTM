<script setup>
import FrameView from '../common/FrameView.vue'

const props = defineProps({
  title: { type: String, required: true },
  subtitle: { type: String, default: '' },
  // Nama token warna: 'bawaan' (biru) atau 'lstm' (oranye, penyambungan).
  tone: { type: String, required: true },
  src: { type: String, required: true },
  videoWidth: { type: Number, default: 960 },
  videoHeight: { type: Number, default: 540 },
  countLine: { type: Object, default: () => ({ a: null, b: null }) },
  areas: { type: Array, default: () => [] },
  // { label, box: [x, y, w, h], trail: [[x, y]...], gapFill?: [[x, y]...] } dalam piksel video.
  tracks: { type: Array, default: () => [] },
  count: { type: Number, required: true },
  inGap: { type: Boolean, default: false },
})

const color = `var(--color-${props.tone})`
const pts = (list) => list.map((p) => p.join(',')).join(' ')

const labelPos = ([x, y]) => ({
  left: `${(x / props.videoWidth) * 100}%`,
  top: `${(y / props.videoHeight) * 100}%`,
  background: color,
})
</script>

<template>
  <div class="min-w-0">
    <div class="mb-1.5 flex h-10 flex-col justify-start">
      <div class="flex items-center gap-2 text-[14px] font-semibold">
        <span class="size-2.5 shrink-0" :style="{ background: color }" />
        {{ title }}
      </div>
      <div v-if="subtitle" class="pl-[18px] text-[13px] text-muted">{{ subtitle }}</div>
    </div>
    <FrameView
      :src="src"
      :video-width="videoWidth"
      :video-height="videoHeight"
      :line="countLine"
      :areas="areas"
      :show-ends="false"
    >
      <template #svg>
        <g v-for="track in tracks" :key="track.label" fill="none" :stroke="color" stroke-linecap="round" stroke-linejoin="round">
          <polyline :points="pts(track.trail)" stroke-width="2.5" vector-effect="non-scaling-stroke" />
          <template v-if="track.gapFill">
            <polyline :points="pts(track.gapFill)" stroke-width="2.5" stroke-dasharray="6 5" vector-effect="non-scaling-stroke" />
            <circle
              v-for="(p, i) in track.gapFill.slice(1)"
              :key="i"
              :cx="p[0]"
              :cy="p[1]"
              r="4"
              fill="#fff"
              stroke-width="2"
              vector-effect="non-scaling-stroke"
            />
          </template>
          <rect
            :x="track.box[0]"
            :y="track.box[1]"
            :width="track.box[2]"
            :height="track.box[3]"
            stroke-width="2"
            :stroke-dasharray="track.gapFill ? '6 5' : null"
            vector-effect="non-scaling-stroke"
          />
        </g>
      </template>

      <span
        v-for="track in tracks"
        :key="track.label"
        class="absolute -translate-y-full px-1 text-[13px] leading-[18px] font-semibold whitespace-nowrap text-white"
        :style="labelPos(track.box)"
      >
        {{ track.label }}
      </span>
      <span v-if="inGap" class="absolute top-2 left-2 rounded-[4px] bg-ink px-2 py-0.5 text-[13px] text-white">
        <em>Frame</em> hilang
      </span>
      <span class="absolute top-2 right-2 rounded-[4px] bg-white px-2 py-0.5 text-[13px] font-semibold">
        Terhitung: {{ count }}
      </span>
    </FrameView>
  </div>
</template>
