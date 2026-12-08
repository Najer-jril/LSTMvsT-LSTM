// Data contoh halaman Hasil. Bentuk mengikuti respons GET /api/jobs/{id}/result (Tabel 3.8).
// Angka konsisten: 6.300 frame (04:12 × 25 fps), 132 celah, 634 frame hilang,
// L = 634/6300 = 10,1%, b̄ = 634/132 = 4,8 frame, celah terpanjang 31 frame.

import { ignoreAreasMock, lineMock } from './upload.js'

const TOTAL_FRAMES = 6300

// Panjang celah per kelompok histogram (k: jumlah celah). Sebaran mengikuti
// distribusi geometrik Gilbert-Elliott dengan b̄ ≈ 5.
const GAP_LENGTHS = [
  [1, 26], [2, 21], [3, 17], [4, 14], [5, 11],
  [6, 8], [7, 8], [8, 5], [9, 4], [10, 4],
  [11, 6], [12, 4], [13, 3], [31, 1],
]

function mulberry32(seed) {
  return () => {
    seed |= 0; seed = (seed + 0x6d2b79f5) | 0
    let t = Math.imul(seed ^ (seed >>> 15), 1 | seed)
    t = (t + Math.imul(t ^ (t >>> 7), 61 | t)) ^ t
    return ((t ^ (t >>> 14)) >>> 0) / 4294967296
  }
}

// Playhead 01:39 (frame 2.478) jatuh di dalam celah pertama kelompok ke-9.
const SHOWN_FRAME = 2478
const SHOWN_CLUSTER = 9

function buildGaps(seed = 42, clusters = 24) {
  const rand = mulberry32(seed)
  const lengths = GAP_LENGTHS.flatMap(([k, n]) => Array(n).fill(k))
  for (let i = lengths.length - 1; i > 0; i--) {
    const j = Math.floor(rand() * (i + 1))
    ;[lengths[i], lengths[j]] = [lengths[j], lengths[i]]
  }
  const span = TOTAL_FRAMES / clusters
  const gaps = []
  let idx = 0
  for (let c = 0; c < clusters && idx < lengths.length; c++) {
    const perCluster = Math.round((lengths.length - idx) / (clusters - c))
    let start = Math.floor(c * span + 40 + rand() * (span * 0.35))
    if (c === SHOWN_CLUSTER) start = SHOWN_FRAME - Math.floor(lengths[idx] / 2)
    for (let g = 0; g < perCluster && idx < lengths.length; g++) {
      const k = lengths[idx++]
      gaps.push({ start, length: k })
      start += k + 1 + Math.floor(rand() * 3)
    }
  }
  return gaps
}

const gaps = buildGaps()
const lost = gaps.reduce((s, g) => s + g.length, 0)

// Posisi playhead diletakkan di tengah sebuah celah, supaya tag "Frame hilang"
// dan jejak putus-putus pada panel kanan memang terjadi pada frame yang tampil.
const currentFrame = SHOWN_FRAME
const fmt = (frame) => {
  const sec = Math.floor(frame / 25)
  return `${String(Math.floor(sec / 60)).padStart(2, '0')}:${String(sec % 60).padStart(2, '0')}`
}

const BINS = [['1', 1, 1], ['2', 2, 2], ['3', 3, 3], ['4', 4, 4], ['5', 5, 5], ['6–10', 6, 10], ['>10', 11, Infinity]]

export const resultMock = {
  file: { name: 'MVI_20011.mp4', width: 960, height: 540, fps: 25, duration: '04:12' },
  config: { pattern: 'Berkelompok', level: 'Sedang', seed: 42, ignoreAreas: ignoreAreasMock },
  totalFrames: TOTAL_FRAMES,
  gaps,
  summary: {
    lossRate: lost / TOTAL_FRAMES,
    meanGap: lost / gaps.length,
    gapCount: gaps.length,
    longestGap: Math.max(...gaps.map((g) => g.length)),
    histogram: BINS.map(([label, lo, hi]) => ({
      label,
      count: gaps.filter((g) => g.length >= lo && g.length <= hi).length,
    })),
  },
  counts: { baseline: 68, lstm: 74 },
  playback: { currentFrame, current: fmt(currentFrame), duration: '04:12', inGap: true },
  // Frame contoh panel hasil: MVI_20011 frame 120, kotak dari anotasi UA-DETRAC.
  // Trajektori = titik tengah bawah kotak. Kendaraan ID 3 melewati garis hitung saat celah:
  // panel bawaan memberinya ID baru (3 → 8), panel penyambungan mempertahankan ID 3 dan
  // menggambar posisi isian (gapFill) putus-putus.
  frameSrc: '/mock/mvi20011-f0120.jpg',
  overlay: {
    countLine: lineMock,
    baseline: [
      { label: 'ID 3 → 8', box: [444, 287, 113, 149], trail: [[516, 133], [515, 151], [513, 176], [507, 222], [503, 281]] },
      { label: 'ID 5', box: [580, 202, 81, 80], trail: [[581, 122], [586, 139], [591, 159], [595, 183], [602, 212], [611, 255], [621, 282]] },
      { label: 'ID 6', box: [670, 174, 80, 66], trail: [[614, 133], [631, 151], [649, 164], [663, 186], [686, 209], [710, 241]] },
      { label: 'ID 7', box: [613, 142, 58, 47], trail: [[616, 101], [623, 117], [627, 135], [633, 169], [642, 189]] },
    ],
    lstm: [
      { label: 'ID 3', box: [444, 287, 113, 149], trail: [[516, 133], [515, 151], [513, 176], [507, 222], [503, 281]], gapFill: [[503, 281], [504, 317], [504, 366], [500, 436]] },
      { label: 'ID 5', box: [580, 202, 81, 80], trail: [[581, 122], [586, 139], [591, 159], [595, 183], [602, 212], [611, 255], [621, 282]] },
      { label: 'ID 6', box: [670, 174, 80, 66], trail: [[614, 133], [631, 151], [649, 164], [663, 186], [686, 209], [710, 241]] },
      { label: 'ID 7', box: [613, 142, 58, 47], trail: [[616, 101], [623, 117], [627, 135], [633, 169], [642, 189]] },
    ],
  },
}
