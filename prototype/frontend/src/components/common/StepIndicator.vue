<script setup>
defineProps({
  number: { type: Number, required: true },
  title: { type: String, required: true },
})
</script>

<template>
  <li class="border-b border-rule py-3 first:pt-0 last:border-b-0">
    <h2 class="flex items-baseline gap-2 text-[15px] font-semibold">
      <span class="text-muted">{{ number }}.</span>
      <span><slot name="title">{{ title }}</slot></span>
    </h2>
    <div class="mt-2">
      <slot />
    </div>
  </li>
</template>
