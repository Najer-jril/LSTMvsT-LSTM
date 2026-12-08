const clamp = (v, lo, hi) => Math.min(hi, Math.max(lo, v))

// Klik pada elemen tampilan (piksel CSS relatif ke elemen) → piksel asli video.
export function toVideoCoords(clickX, clickY, displayW, displayH, videoW, videoH) {
  return {
    x: clamp(Math.round((clickX * videoW) / displayW), 0, videoW - 1),
    y: clamp(Math.round((clickY * videoH) / displayH), 0, videoH - 1),
  }
}

// Piksel video → koordinat pada elemen tampilan.
export function toDisplayCoords(videoX, videoY, displayW, displayH, videoW, videoH) {
  return {
    x: (videoX * displayW) / videoW,
    y: (videoY * displayH) / videoH,
  }
}

// Titik di dalam poligon (ray casting). Poligon: array {x, y} dalam piksel video.
export function pointInPolygon(p, polygon) {
  let inside = false
  for (let i = 0, j = polygon.length - 1; i < polygon.length; j = i++) {
    const a = polygon[i]
    const b = polygon[j]
    if (a.y > p.y !== b.y > p.y && p.x < ((b.x - a.x) * (p.y - a.y)) / (b.y - a.y) + a.x) inside = !inside
  }
  return inside
}

const cross = (o, a, b) => (a.x - o.x) * (b.y - o.y) - (a.y - o.y) * (b.x - o.x)

function segmentsCross(p1, p2, q1, q2) {
  const d1 = cross(q1, q2, p1)
  const d2 = cross(q1, q2, p2)
  const d3 = cross(p1, p2, q1)
  const d4 = cross(p1, p2, q2)
  return d1 * d2 < 0 && d3 * d4 < 0
}

// Ruas a–b seluruhnya di dalam poligon: kedua ujung di dalam dan tidak memotong tepi mana pun.
export function segmentInsidePolygon(a, b, polygon) {
  if (!pointInPolygon(a, polygon) || !pointInPolygon(b, polygon)) return false
  return polygon.every((q1, i) => !segmentsCross(a, b, q1, polygon[(i + 1) % polygon.length]))
}
