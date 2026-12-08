<script setup>
import { computed } from 'vue'
import FrameView from '../common/FrameView.vue'

const props = defineProps({
  src: { type: String, default: null },
  videoWidth: { type: Number, default: 960 },
  videoHeight: { type: Number, default: 540 },
  disabled: { type: Boolean, default: false },
  // 'line': klik menaruh A lalu B. 'area': klik menambah titik ke poligon yang sedang digambar.
  mode: { type: String, default: 'line' },
  areas: { type: Array, default: () => [] },
  draft: { type: Array, default: null },
})

const emit = defineEmits(['area-point', 'close-draft'])

// Klik pertama menaruh A, klik kedua B; klik berikutnya diabaikan sampai garis direset.
const line = defineModel({ type: Object, required: true })

const interactive = computed(() => !props.disabled && (props.mode === 'area' || !line.value.b))

function onPoint(p) {
  if (props.disabled) return
  if (props.mode === 'area') emit('area-point', p)
  else if (!line.value.a) line.value = { a: p, b: null }
  else if (!line.value.b) line.value = { ...line.value, b: p }
}

</script>

<template>
  <div>
    <FrameView
      v-if="src"
      :src="src"
      :video-width="videoWidth"
      :video-height="videoHeight"
      :line="line"
      :areas="areas"
      :draft="mode === 'area' ? draft : null"
      :interactive="interactive"
      @point="onPoint"
      @close-draft="emit('close-draft')"
    />
    <div v-else class="flex aspect-video w-full items-center justify-center border border-dashed border-[#C8C8C8] bg-panel px-6 text-center">
      <p class="text-[14px] text-muted">Pilih berkas video untuk menampilkan frame pertama.</p>
    </div>
    <p v-if="src" class="mt-2 text-[13px] text-muted">Koordinat dalam piksel video ({{ videoWidth }} × {{ videoHeight }})</p>
  </div>
</template>
