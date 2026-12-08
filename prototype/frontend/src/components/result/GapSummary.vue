<script setup>
import { computed, ref } from 'vue'
import { useElementWidth } from '../../composables/useElementWidth.js'

const props = defineProps({
  summary: { type: Object, required: true },
})

const percent = new Intl.NumberFormat('id-ID', { style: 'percent', minimumFractionDigits: 1, maximumFractionDigits: 1 })
const decimal = new Intl.NumberFormat('id-ID', { minimumFractionDigits: 1, maximumFractionDigits: 1 })
const integer = new Intl.NumberFormat('id-ID')

const stats = computed(() => [
  { label: 'Laju kehilangan', symbol: 'L', value: percent.format(props.summary.lossRate) },
  { label: 'Rata-rata panjang celah', symbol: 'b̄', value: decimal.format(props.summary.meanGap), unit: 'frame' },
  { label: 'Jumlah celah', value: integer.format(props.summary.gapCount) },
  { label: 'Celah terpanjang', value: integer.format(props.summary.longestGap), unit: 'frame' },
])

// Grafik dalam piksel CSS agar teks tetap 13 px berapa pun lebar panel.
const HEIGHT = 150
const PAD = { top: 8, right: 0, bottom: 40, left: 44 }

const chart = ref(null)
const width = useElementWidth(chart)

// Skala y dengan langkah bulat dan tik teratas di atas nilai maksimum.
const scale = computed(() => {
  const max = Math.max(...props.summary.histogram.map((b) => b.count), 1)
  const step = [1, 2, 5, 10, 20, 50, 100].find((s) => max / s <= 3) ?? 100
  const top = Math.ceil((max + 1) / step) * step
  const ticks = Array.from({ length: top / step + 1 }, (_, i) => i * step)
  return { top, ticks }
})

const plotH = HEIGHT - PAD.top - PAD.bottom
const baseline = HEIGHT - PAD.bottom
const yOf = (v) => baseline - (v / scale.value.top) * plotH

const bars = computed(() => {
  const bins = props.summary.histogram
  const plotW = Math.max(0, width.value - PAD.left - PAD.right)
  const slot = plotW / bins.length
  const barW = slot * 0.62
  return bins.map((b, i) => {
    const cx = PAD.left + slot * i + slot / 2
    const y = yOf(b.count)
    return { ...b, cx, x: cx - barW / 2, y, w: barW, h: baseline - y }
  })
})
</script>

<template>
  <section class="rounded-[6px] border border-rule px-5 py-4">
    <h2 class="text-[15px] font-semibold">Ringkasan celah</h2>

    <div class="mt-3 grid grid-cols-[minmax(0,5fr)_minmax(0,6fr)] gap-6">
      <dl class="grid grid-cols-2 content-start gap-x-4 gap-y-3">
        <div v-for="s in stats" :key="s.label">
          <dt class="text-[13px] leading-[18px] text-muted">
            {{ s.label }}<template v-if="s.symbol">{{ "\u00a0" }}<em class="font-serif text-[14px]">{{ s.symbol }}</em></template>
          </dt>
          <dd class="text-[18px] font-semibold">
            {{ s.value }}<span v-if="s.unit" class="ml-1 text-[14px] font-normal"><em>{{ s.unit }}</em></span>
          </dd>
        </div>
      </dl>

      <div ref="chart" class="min-w-0">
        <svg v-if="width" :width="width" :height="HEIGHT" class="block text-[13px]" role="img" aria-label="Sebaran panjang celah">
          <text
            :transform="`translate(7 ${PAD.top + plotH / 2}) rotate(-90)`"
            text-anchor="middle"
            dominant-baseline="middle"
            fill="var(--color-muted)"
          >
            Jumlah celah
          </text>
          <g v-for="t in scale.ticks" :key="t">
            <line v-if="t > 0" :x1="PAD.left" :x2="width" :y1="yOf(t) + 0.5" :y2="yOf(t) + 0.5" stroke="var(--color-rule)" />
            <text :x="PAD.left - 6" :y="yOf(t)" text-anchor="end" dominant-baseline="middle" fill="var(--color-muted)">{{ t }}</text>
          </g>
          <g v-for="b in bars" :key="b.label">
            <rect :x="b.x" :y="b.y" :width="b.w" :height="b.h" fill="#9B9B9B" />
            <text :x="b.cx" :y="baseline + 16" text-anchor="middle" fill="var(--color-muted)">{{ b.label }}</text>
          </g>
          <line :x1="PAD.left" :x2="width" :y1="baseline + 0.5" :y2="baseline + 0.5" stroke="var(--color-ink)" />
          <text :x="PAD.left + (width - PAD.left) / 2" :y="HEIGHT - 4" text-anchor="middle" fill="var(--color-muted)">
            Panjang celah (<tspan font-style="italic">frame</tspan>)
          </text>
        </svg>
      </div>
    </div>
  </section>
</template>
