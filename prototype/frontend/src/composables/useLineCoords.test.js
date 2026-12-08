import { describe, expect, it } from 'vitest'
import { pointInPolygon, segmentInsidePolygon, toDisplayCoords, toVideoCoords } from './useLineCoords.js'

describe('toVideoCoords', () => {
  it('skala 1:1 mempertahankan koordinat', () => {
    expect(toVideoCoords(212, 388, 960, 540, 960, 540)).toEqual({ x: 212, y: 388 })
  })

  it('tampilan setengah ukuran dikalikan dua', () => {
    expect(toVideoCoords(106, 194, 480, 270, 960, 540)).toEqual({ x: 212, y: 388 })
  })

  it('membulatkan ke piksel terdekat', () => {
    expect(toVideoCoords(100.3, 50.8, 480, 270, 960, 540)).toEqual({ x: 201, y: 102 })
  })

  it('membatasi titik di tepi dan di luar elemen', () => {
    expect(toVideoCoords(480, 270, 480, 270, 960, 540)).toEqual({ x: 959, y: 539 })
    expect(toVideoCoords(-5, -1, 480, 270, 960, 540)).toEqual({ x: 0, y: 0 })
    expect(toVideoCoords(600, 400, 480, 270, 960, 540)).toEqual({ x: 959, y: 539 })
  })
})

describe('toDisplayCoords', () => {
  it('bolak-balik mengembalikan titik semula (toleransi 1 px)', () => {
    const sizes = [
      [480, 270],
      [737, 414.5],
      [1280, 720],
    ]
    for (const [dw, dh] of sizes) {
      for (const [cx, cy] of [[0, 0], [123.4, 56.7], [dw / 2, dh / 3], [dw - 1, dh - 1]]) {
        const v = toVideoCoords(cx, cy, dw, dh, 960, 540)
        const d = toDisplayCoords(v.x, v.y, dw, dh, 960, 540)
        expect(Math.abs(d.x - cx)).toBeLessThanOrEqual(1)
        expect(Math.abs(d.y - cy)).toBeLessThanOrEqual(1)
      }
    }
  })
})

describe('area diabaikan', () => {
  const triangle = [{ x: 638, y: 539 }, { x: 959, y: 363 }, { x: 959, y: 539 }]
  // Poligon cekung (bentuk L) untuk menguji ruas yang keluar-masuk area.
  const ell = [{ x: 0, y: 0 }, { x: 100, y: 0 }, { x: 100, y: 40 }, { x: 40, y: 40 }, { x: 40, y: 100 }, { x: 0, y: 100 }]

  it('mendeteksi titik di dalam dan di luar poligon', () => {
    expect(pointInPolygon({ x: 900, y: 520 }, triangle)).toBe(true)
    expect(pointInPolygon({ x: 700, y: 400 }, triangle)).toBe(false)
  })

  it('garis hitung contoh tidak berada di dalam area', () => {
    expect(segmentInsidePolygon({ x: 544, y: 432 }, { x: 690, y: 508 }, triangle)).toBe(false)
  })

  it('ruas dengan kedua ujung di dalam dianggap di dalam', () => {
    expect(segmentInsidePolygon({ x: 900, y: 520 }, { x: 950, y: 450 }, triangle)).toBe(true)
  })

  it('ruas yang keluar dari poligon cekung tidak dianggap di dalam', () => {
    expect(segmentInsidePolygon({ x: 90, y: 20 }, { x: 20, y: 90 }, ell)).toBe(false)
    expect(segmentInsidePolygon({ x: 10, y: 10 }, { x: 20, y: 90 }, ell)).toBe(true)
  })
})
