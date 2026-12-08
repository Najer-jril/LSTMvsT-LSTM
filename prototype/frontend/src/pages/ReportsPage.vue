<script setup>
import { ref } from 'vue'
import { reportUrl } from '../api/client.js'
import AppBar from '../components/common/AppBar.vue'
import PageFrame from '../components/common/PageFrame.vue'

// Laporan HTML interaktif RM1 (Fase E) dan RM2 (Fase F), disajikan apa adanya.
const tab = ref('rm1')
const tabs = [
  { id: 'rm1', label: 'RM1: akurasi prediksi posisi', hint: 'Saat frame hilang, seberapa dekat prediksi posisi tiap model dengan ground truth. Angka lebih kecil = lebih bagus.' },
  { id: 'rm2', label: 'RM2: ID dan hitungan kendaraan', hint: 'Apakah kendaraan tetap dikenali dengan ID yang sama dan dihitung dengan benar saat frame hilang.' },
]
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
      <p class="mt-2 text-[13px] text-[#666]">{{ tabs.find(t => t.id === tab).hint }} Arahkan kursor ke grafik untuk melihat angka.</p>
      <iframe :key="tab" :src="reportUrl(tab)" class="mt-3 min-h-[1200px] w-full flex-1 rounded-[6px] border border-rule" :title="tab" />
    </main>
  </PageFrame>
</template>
