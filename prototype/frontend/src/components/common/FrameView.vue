<script setup>
import { computed, ref } from 'vue'
import { toVideoCoords } from '../../composables/useLineCoords.js'

// Frame video 16:9 dengan overlay SVG (piksel video) dan overlay HTML (posisi persen).
// Garis hitung hitam 2 px dengan halo putih tipis; label A/B berupa HTML agar ukurannya tetap 13 px.
// Area diabaikan: arsir abu transparan, tepi abu putus-putus.
const props = defineProps({
  src: { type: String, required: true },
  videoWidth: { type: Number, default: 960 },
  videoHeight: { type: Number, default: 540 },
  line: { type: Object, default: () => ({ a: null, b: null }) },
  interactive: { type: Boolean, default: false },
  // Tampilkan label A dan B pada ujung garis hitung.
  showEnds: { type: Boolean, default: true },
  // Poligon tertutup: array dari array {x, y}.
  areas: { type: Array, default: () => [] },
  // Poligon yang sedang digambar, atau null.
  draft: { type: Array, default: null },
})

const emit = defineEmits(['point', 'close-draft'])

const stage = ref(null)

const points = computed(() =>
  [
    ['A', props.line.a],
    ['B', props.line.b],
  ].filter(([, p]) => p),
)

const toPoints = (polygon) => polygon.map((p) => `${p.x},${p.y}`).join(' ')

// Label area di pojok kanan bawah kotak pembatas poligon, 8 px ke dalam (seperti frame hasil render).
const pct = (p) => ({
  left: `${(p.x / props.videoWidth) * 100}%`,
  top: `${(p.y / props.videoHeight) * 100}%`,
})

function onClick(event) {
  if (!props.interactive) return
  const rect = stage.value.getBoundingClientRect()
  emit(
    'point',
    toVideoCoords(
      event.clientX - rect.left,
      event.clientY - rect.top,
      rect.width,
      rect.height,
      props.videoWidth,
      props.videoHeight,
    ),
  )
}
</script>

<template>
  <div
    ref="stage"
    class="@container relative aspect-video w-full overflow-hidden bg-rule select-none"
    :class="{ 'cursor-crosshair': interactive }"
    @click="onClick"
  >
    <img :src="src" alt="" class="absolute inset-0 size-full object-fill" draggable="false" />
    <svg
      class="absolute inset-0 size-full"
      :viewBox="`0 0 ${videoWidth} ${videoHeight}`"
      preserveAspectRatio="none"
      aria-hidden="true"
    >
      <defs>
        <pattern id="area-hatch" width="10" height="10" patternUnits="userSpaceOnUse" patternTransform="rotate(45)">
          <rect width="10" height="10" fill="#6B6B6B" fill-opacity="0.35" />
          <line x1="0" y1="0" x2="0" y2="10" stroke="#FFFFFF" stroke-opacity="0.45" stroke-width="3" />
        </pattern>
      </defs>
      <polygon
        v-for="(polygon, i) in areas"
        :key="`area-${i}`"
        :points="toPoints(polygon)"
        fill="url(#area-hatch)"
        stroke="#D4D4D4"
        stroke-width="2"
        stroke-dasharray="7 5"
        stroke-linejoin="round"
        vector-effect="non-scaling-stroke"
      />
      <template v-if="draft?.length">
        <polygon v-if="draft.length >= 3" :points="toPoints(draft)" fill="#6B6B6B" fill-opacity="0.3" />
        <polyline
          :points="toPoints(draft)"
          fill="none"
          stroke="#fff"
          stroke-width="2"
          stroke-dasharray="7 5"
          stroke-linejoin="round"
          vector-effect="non-scaling-stroke"
        />
      </template>
      <g v-if="line.a && line.b" fill="none" stroke-linecap="round">
        <line
          :x1="line.a.x"
          :y1="line.a.y"
          :x2="line.b.x"
          :y2="line.b.y"
          stroke="#fff"
          stroke-width="4"
          vector-effect="non-scaling-stroke"
        />
        <line
          :x1="line.a.x"
          :y1="line.a.y"
          :x2="line.b.x"
          :y2="line.b.y"
          stroke="#000"
          stroke-width="2"
          vector-effect="non-scaling-stroke"
        />
      </g>
      <slot name="svg" />
    </svg>
    <span
      v-for="[name, p] in showEnds ? points : []"
      :key="name"
      class="absolute flex size-[22px] -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border-2 border-black bg-white text-[13px] leading-none font-semibold"
      :style="pct(p)"
    >
      {{ name }}
    </span>
    <template v-if="draft?.length">
      <span
        v-for="(p, i) in draft.slice(1)"
        :key="`draft-${i}`"
        class="pointer-events-none absolute size-2.5 -translate-x-1/2 -translate-y-1/2 rounded-full border-2 border-ink bg-white"
        :style="pct(p)"
      />
      <button
        type="button"
        aria-label="Tutup area"
        class="absolute size-4 -translate-x-1/2 -translate-y-1/2 cursor-pointer rounded-full border-2 border-ink bg-white hover:scale-125 focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-white"
        :style="pct(draft[0])"
        @click.stop="emit('close-draft')"
      />
    </template>
    <slot />
  </div>
</template>
