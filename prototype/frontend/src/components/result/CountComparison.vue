<script setup>
import { computed } from 'vue'

const props = defineProps({
  counts: { type: Object, required: true },
  labels: { type: Object, default: () => ({ left: 'ByteTrack bawaan', right: 'ByteTrack + penyambungan' }) },
  groundTruth: { type: Number, default: null },
})

const max = computed(() => Math.max(props.counts.baseline, props.counts.lstm, props.groundTruth ?? 0, 1) * 1.15)
const pct = (v) => `${(v / max.value) * 100}%`

const rows = computed(() => [
  { label: props.labels.left, value: props.counts.baseline, color: 'var(--color-bawaan)' },
  { label: props.labels.right, value: props.counts.lstm, color: 'var(--color-lstm)' },
])

const difference = computed(() => Math.abs(props.counts.lstm - props.counts.baseline))
</script>

<template>
  <section class="rounded-[6px] border border-rule px-5 py-4">
    <h2 class="text-[15px] font-semibold">Jumlah kendaraan terhitung</h2>

    <div class="mt-3 space-y-2.5">
      <div v-for="row in rows" :key="row.label" class="grid grid-cols-[220px_1fr] items-center gap-3">
        <span class="text-[14px]">{{ row.label }}</span>
        <div class="relative mr-10 h-6">
          <div class="absolute inset-y-0 left-0 rounded-r-[2px]" :style="{ width: pct(row.value), background: row.color }" />
          <span class="absolute top-1/2 -translate-y-1/2 pl-2 text-[16px] leading-none font-semibold" :style="{ left: pct(row.value) }">
            {{ row.value }}
          </span>
        </div>
      </div>
    </div>

    <p class="mt-3 text-[14px] font-semibold">Selisih: {{ difference }} kendaraan</p>
    <p v-if="groundTruth == null" class="mt-1 text-[13px] leading-[18px] text-muted">
      Video unggahan tidak memiliki <em>ground truth</em>. Selisih menunjukkan perbedaan kedua <em>tracker</em>, bukan akurasi.
    </p>
    <p v-else class="mt-1 text-[13px] leading-[18px] text-muted">
      Jumlah kendaraan GT yang melintasi garis hitung: <span class="font-semibold text-ink">{{ groundTruth }}</span>.
    </p>
  </section>
</template>
