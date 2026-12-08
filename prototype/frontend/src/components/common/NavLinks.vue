<script setup>
const links = [
  { to: { name: 'upload' }, label: 'Unggah video' },
  { to: { name: 'demo' }, label: 'Demo validasi' },
  { to: { name: 'reports' }, label: 'Hasil RM1 / RM2' },
]
</script>

<template>
  <nav class="flex items-center gap-1 text-[14px]">
    <RouterLink
      v-for="l in links"
      :key="l.label"
      :to="l.to"
      class="rounded-[4px] px-3 py-1.5 hover:bg-panel focus-visible:outline-2 focus-visible:outline-ink"
      active-class="font-semibold underline underline-offset-4"
    >
      {{ l.label }}
    </RouterLink>
  </nav>
</template>
