import { defineConfig } from 'vite'
import vue from '@vitejs/plugin-vue'
import tailwindcss from '@tailwindcss/vite'

// Frame contoh mode mock: frame pertama MVI_20011 (UA-DETRAC).
const mockFrame = '/mock/mvi20011-f0001.jpg'

export default defineConfig({
  plugins: [vue(), tailwindcss()],
  define: { 'import.meta.env.VITE_MOCK_FRAME': JSON.stringify(mockFrame) },
  server: { port: 5173, strictPort: true, proxy: { '/api': 'http://localhost:8000' } },
})
