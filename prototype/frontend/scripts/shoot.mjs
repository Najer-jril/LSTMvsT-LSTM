// Gambar 3.10–3.12: bingkai 1280 × 800 px, skala 2 (2560 px ≈ 406 dpi pada lebar cetak 16 cm).
// Jalankan `npm run dev` lebih dulu.
import { chromium } from 'playwright'
import { mkdir } from 'node:fs/promises'
import { fileURLToPath } from 'node:url'

const out = new URL('../../docs/figures/', import.meta.url)
await mkdir(out, { recursive: true })

const shots = [
  ['/?mock=filled', 'gambar-3-10-unggah.png'],
  ['/?mock=processing', 'gambar-3-11-pemrosesan.png'],
  ['/results/demo', 'gambar-3-12-hasil.png'],
]

const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1280, height: 800 }, deviceScaleFactor: 2 })
for (const [path, file] of shots) {
  await page.goto(`http://localhost:5173${path}`, { waitUntil: 'networkidle' })
  await page.evaluate(() => document.fonts.ready)
  const height = await page.evaluate(() => document.querySelector('[data-shot]').scrollHeight)
  if (height > 800) console.warn(`${file}: isi ${height} px, melebihi bingkai 800 px`)
  await page.screenshot({ path: fileURLToPath(new URL(file, out)), clip: { x: 0, y: 0, width: 1280, height: 800 } })
}
await browser.close()
