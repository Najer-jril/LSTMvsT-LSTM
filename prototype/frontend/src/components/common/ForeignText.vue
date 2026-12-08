<script setup>
import { computed } from 'vue'

// Teks dengan istilah asing dicetak miring, sama dengan naskah.
const TERMS = /(ground truth|frame rate|frame|seed|tracker)/gi

const props = defineProps({
  text: { type: String, required: true },
})

const parts = computed(() =>
  props.text.split(TERMS).filter(Boolean).map((value) => ({ value, foreign: new RegExp(`^${TERMS.source}$`, 'i').test(value) })),
)
</script>

<template>
  <template v-for="(p, i) in parts" :key="i"><em v-if="p.foreign">{{ p.value }}</em><template v-else>{{ p.value }}</template></template>
</template>
