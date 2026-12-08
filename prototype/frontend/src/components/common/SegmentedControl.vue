<script setup>
defineProps({
  options: { type: Array, required: true },
  label: { type: String, required: true },
  disabled: { type: Boolean, default: false },
})

const model = defineModel({ type: String, default: null })
</script>

<template>
  <div
    role="radiogroup"
    :aria-label="label"
    :aria-disabled="disabled"
    class="inline-flex overflow-hidden rounded-[4px] border"
    :class="disabled ? 'border-rule' : 'border-[#C8C8C8]'"
  >
    <button
      v-for="(option, i) in options"
      :key="option"
      type="button"
      role="radio"
      :aria-checked="model === option"
      :disabled="disabled"
      class="h-8 px-2.5 text-[14px] whitespace-nowrap enabled:cursor-pointer focus-visible:relative focus-visible:outline-2 focus-visible:-outline-offset-2 focus-visible:outline-ink"
      :class="[
        i > 0 && (disabled ? 'border-l border-rule' : 'border-l border-[#C8C8C8]'),
        model === option
          ? disabled ? 'bg-rule text-muted' : 'bg-ink text-white'
          : disabled ? 'bg-panel text-[#A3A3A3]' : 'bg-surface text-ink hover:bg-panel',
      ]"
      @click="model = option"
    >
      {{ option }}
    </button>
  </div>
</template>
