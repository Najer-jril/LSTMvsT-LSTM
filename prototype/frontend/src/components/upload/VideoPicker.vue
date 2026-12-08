<script setup>
import { ref } from 'vue'

defineProps({
  upload: { type: Object, default: null },
  disabled: { type: Boolean, default: false },
})

const emit = defineEmits(['select'])

const input = ref(null)

function onChange(event) {
  const [file] = event.target.files
  if (file) emit('select', file)
  event.target.value = ''
}
</script>

<template>
  <div>
    <input ref="input" type="file" accept="video/mp4" class="hidden" @change="onChange" />
    <button
      type="button"
      :disabled="disabled"
      class="h-8 rounded-[4px] border px-3 text-[14px] enabled:cursor-pointer enabled:border-[#C8C8C8] enabled:bg-surface enabled:hover:bg-panel disabled:border-rule disabled:text-[#A3A3A3]"
      @click="input.click()"
    >
      Pilih berkas
    </button>
    <p v-if="upload" class="mt-2 truncate text-[14px]" :class="{ 'text-muted': disabled }">
      {{ upload.fileName }} · {{ upload.width }} × {{ upload.height }} · {{ upload.fps }} fps · {{ upload.duration }}
    </p>
    <p class="mt-1 text-[13px] text-muted">MP4, 20–30 fps, paling lama 10 menit.</p>
  </div>
</template>
