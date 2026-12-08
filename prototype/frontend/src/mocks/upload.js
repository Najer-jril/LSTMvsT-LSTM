export const uploadMock = {
  uploadId: 'demo',
  fileName: 'MVI_20011.mp4',
  width: 960,
  height: 540,
  fps: 25,
  duration: '04:12',
}

// Garis hitung dan area diabaikan contoh dalam piksel video (MVI_20011 UA-DETRAC, 960 × 540).
// Dipakai juga oleh mocks/result.js agar posisinya identik di halaman Unggah dan Hasil.
export const lineMock = { a: { x: 350, y: 330 }, b: { x: 830, y: 330 } }

// Lajur parkir di sisi kiri jalan.
export const ignoreAreasMock = [
  [{ x: 0, y: 215 }, { x: 330, y: 75 }, { x: 465, y: 28 }, { x: 485, y: 40 }, { x: 345, y: 135 }, { x: 205, y: 270 }, { x: 0, y: 365 }],
]

export const configMock = { pattern: 'Berkelompok', level: 'Sedang', seed: 42 }
