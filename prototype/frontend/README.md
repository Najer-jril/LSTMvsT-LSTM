# Frontend: Sistem Penghitungan Kendaraan dengan Penyambungan Lintasan

Mockup frontend untuk sistem penghitungan kendaraan pada jalan dengan dan tanpa penyambungan lintasan (trajectory linking). Dibangun dengan Vue 3, Vite, Tailwind CSS v4, dan Vue Router.

## Setup

```bash
npm install
```

## Development

Jalankan dev server di `http://localhost:5173`:

```bash
npm run dev
```

Dev server mendukung:
- Hot reload komponen
- Mock mode otomatis (tanpa backend)
- Screenshot queries (`?mock=filled`, `?mock=processing`)

## Build

Bundel untuk produksi ke folder `dist/`:

```bash
npm run build
```

Preview hasil build:

```bash
npm run preview
```

## Test

Jalankan semua unit test:

```bash
npm test
```

Test mencakup:
- Konversi koordinat video ↔ display
- Deteksi titik dalam poligon (area diabaikan)
- Validasi garis dalam poligon

## Screenshot

Buat screenshot otomatis untuk ketiga halaman (Unggah, Pemrosesan, Hasil) dengan viewport 1440×900:

```bash
npm run shoot
```

Output simpan di `../docs/figures/`:
- `gambar-3-10-unggah.png`
- `gambar-3-11-pemrosesan.png`
- `gambar-3-12-hasil.png`

## Mock Mode

Dev server selalu pakai data contoh tanpa backend:
- Halaman Unggah: data video demo, garis hitung contoh, area diabaikan
- Halaman Pemrosesan: progress berdasar waktu (46% + 6% per detik)
- Halaman Hasil: data celah, overlay lintasan, histogram

Trigger screenshot:
- `?mock=filled`: state Unggah terisi lengkap
- `?mock=processing`: progress dibekukan di 70%

## Struktur

```
src/
├── api/
│   └── client.js          # API endpoints (mock dan real)
├── components/
│   ├── common/            # Komponen bersama (AppBar, FrameView, dll)
│   ├── upload/            # Komponen halaman Unggah
│   └── result/            # Komponen halaman Hasil
├── composables/           # Logika reusable (koordinat, polling)
├── mocks/                 # Data contoh
├── pages/                 # Halaman utama (UploadPage, ResultPage)
├── router.js              # Vue Router
└── main.js                # Entry point

public/
├── mock/
│   ├── frame0.jpg                      # Frame video pertama (960×540)
│   ├── frame80_clean_garis_hitung.svg  # Frame hasil LSTM
│   └── frame80_hilang_garis_hitung.svg # Frame hasil baseline
└── index.html

scripts/
└── shoot.mjs              # Screenshot Playwright
```

## Dependencies

- **Vue 3.5**: Framework UI
- **Vue Router 4**: Routing (halaman Unggah, Hasil)
- **Tailwind CSS v4**: Styling dengan `@theme` tokens
- **Vite 8**: Build tool
- **Vitest**: Unit test
- **Playwright**: Screenshot otomatis
- **Public Sans**: Font

## Konfigurasi Tailwind

Token warna di `input.css`:
- `--color-bawaan`: #C27803
- `--color-lstm`: #1565A8
- `--color-error`: #DC2626

## Env Variables

- `VITE_USE_MOCK`: default `true` (gunakan mock data)
- `VITE_MOCK_FRAME`: path frame pertama (`/mock/frame0.jpg` atau `/mock/frame0.svg`)

## Notes

- Layout responsif (mobile 390px, tablet 768px, desktop 1440px)
- Semua koordinat dalam piksel video asli (960×540)
- Area diabaikan: polygon tertutup dengan ≥3 titik
- Garis hitung: segment A–B tidak boleh dalam area diabaikan
