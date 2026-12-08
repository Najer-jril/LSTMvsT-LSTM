<script setup>
import ForeignText from '../common/ForeignText.vue'

defineProps({
  job: { type: Object, required: true },
})
</script>

<template>
  <div>
    <div class="flex items-baseline justify-between text-[14px]">
      <span class="font-semibold">Memproses video</span>
      <span>{{ job.progress }}%</span>
    </div>
    <div
      class="mt-2 h-2 overflow-hidden rounded-[2px] bg-rule"
      role="progressbar"
      aria-label="Memproses video"
      :aria-valuenow="job.progress"
      aria-valuemin="0"
      aria-valuemax="100"
    >
      <div class="h-full bg-ink" :style="{ width: `${job.progress}%` }" />
    </div>
    <ol class="mt-3 space-y-1 text-[14px]">
      <li v-for="stage in job.stages" :key="stage.label" :class="{ 'text-muted': stage.state !== 'running' }">
        <ForeignText :text="stage.label" /> — <span :class="{ 'font-semibold': stage.state === 'running' }"><ForeignText :text="stage.status" /></span>
      </li>
    </ol>
    <p class="mt-3 text-[13px] text-muted">Halaman Hasil terbuka otomatis setelah selesai.</p>
  </div>
</template>
