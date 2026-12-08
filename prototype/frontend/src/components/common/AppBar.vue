<script setup>
import NavLinks from './NavLinks.vue'
</script>

<template>
  <header class="flex h-12 shrink-0 items-center justify-between gap-4 border-b border-rule bg-surface px-6">
    <span class="truncate text-[15px] font-semibold">Penyambungan Trajektori Kendaraan</span>
    <NavLinks />
    <slot />
  </header>
</template>
