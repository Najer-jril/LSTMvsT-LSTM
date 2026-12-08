<script setup>
import { ref } from 'vue'
import { reportUrl } from '../api/client.js'
import AppBar from '../components/common/AppBar.vue'
import PageFrame from '../components/common/PageFrame.vue'

// Laporan HTML interaktif RM1 (Fase E) dan RM2 (Fase F), disajikan apa adanya.
const tab = ref('rm1')
const tabs = [{ id: 'rm1', label: 'Hasil RM1 (akurasi pengisian celah)' }, { id: 'rm2', label: 'Hasil RM2 (identitas dan hitungan)' }]
</script>

<template>
  <PageFrame>
    <template #bar><AppBar /></template>
    <main class="flex flex-1 flex-col px-6 pt-3 pb-4">
      <div class="flex gap-2">
        <button v-for="t in tabs" :key="t.id" type="button" class="h-8 rounded-[4px] border px-3 text-[14px]"
                :class="tab === t.id ? 'border-ink bg-ink text-white' : 'border-[#C8C8C8] hover:bg-panel'" @click="tab = t.id">
          {{ t.label }}
        </button>
      </div>
      <iframe :key="tab" :src="reportUrl(tab)" class="mt-3 min-h-[1200px] w-full flex-1 rounded-[6px] border border-rule" :title="tab" />
    </main>
  </PageFrame>
</template>
