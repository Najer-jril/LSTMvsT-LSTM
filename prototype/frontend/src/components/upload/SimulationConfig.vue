<script setup>
import SegmentedControl from '../common/SegmentedControl.vue'

const NO_SIMULATION = 'Tanpa simulasi'

defineProps({
  disabled: { type: Boolean, default: false },
})

const config = defineModel({ type: Object, required: true })

const patterns = [NO_SIMULATION, 'Seragam', 'Acak', 'Berkelompok']
const levels = ['Ringan', 'Sedang', 'Berat']

function setPattern(pattern) {
  config.value = { ...config.value, pattern, level: pattern === NO_SIMULATION ? null : config.value.level }
}

function setSeed(event) {
  const seed = Number.parseInt(event.target.value, 10)
  config.value = { ...config.value, seed: Number.isNaN(seed) ? 0 : seed }
}
</script>

<template>
  <div class="space-y-3">
    <div>
      <div class="mb-1 text-[13px] text-muted">Pola</div>
      <SegmentedControl
        label="Pola"
        :options="patterns"
        :model-value="config.pattern"
        :disabled="disabled"
        @update:model-value="setPattern"
      />
    </div>
    <div class="flex items-end gap-6">
      <div>
        <div class="mb-1 text-[13px] text-muted">Tingkat</div>
        <SegmentedControl
          label="Tingkat"
          :options="levels"
          :model-value="config.level"
          :disabled="disabled || config.pattern === NO_SIMULATION"
          @update:model-value="config = { ...config, level: $event }"
        />
      </div>
      <div>
        <label for="seed" class="mb-1 block text-[13px] text-muted"><em>Seed</em></label>
        <input
          id="seed"
          type="number"
          min="0"
          step="1"
          :value="config.seed"
          :disabled="disabled || config.pattern === NO_SIMULATION"
          class="h-8 w-20 rounded-[4px] border border-[#C8C8C8] bg-surface px-2 text-[14px] disabled:border-rule disabled:bg-panel disabled:text-[#A3A3A3] focus-visible:outline-2 focus-visible:outline-offset-1 focus-visible:outline-ink"
          @input="setSeed"
        />
      </div>
    </div>
  </div>
</template>
