// 2.890 / 6.300 frame = 45,9% ≈ 46%.
export const jobMock = {
  jobId: 'demo',
  status: 'running',
  progress: 46,
  stages: [
    { label: 'Simulasi kehilangan frame', status: 'selesai', state: 'done' },
    { label: 'Deteksi dan pelacakan', status: 'frame 2.890 dari 6.300', state: 'running' },
    { label: 'Render video hasil', status: 'menunggu', state: 'waiting' },
  ],
}
