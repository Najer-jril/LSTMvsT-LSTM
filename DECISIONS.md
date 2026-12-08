# Decisions

Format: Keputusan | Alasan | Alternatif. Only decisions not fixed by the proposal or the brief.

| ID | Keputusan | Alasan | Alternatif |
|---|---|---|---|
| D-A01 | Repo v2 dibangun di repo ini (`LSTMvsT-LSTM`), struktur `tatrack-v2/` dari brief diletakkan di root repo. | Repo baru sudah ada dan kosong; tidak perlu folder tambahan. | Subfolder `tatrack-v2/`. |
| D-A02 | Split dibaca dari file sumber asli `data/exp4/splits_pilot.json` dan diverifikasi dengan sha256 `51a93787…` (cocok). Daftar sekuens di `configs/data.yaml` juga harus sama persis. `splits.json` hanya salinan baca-manusia dan tidak dipakai pipeline. | Hash sumber kini bisa dicek langsung, jadi tidak perlu hash salinan. | Verifikasi lewat salinan `splits.json` (sha256 `7a9d2e4d…`, versi awal keputusan ini). |
| D-A03 | Kotak diberi tanda ignored kalau titik pusatnya ada di dalam kotak ignored region (`flag_rule: center_inside`). Kotak tidak dibuang (`drop_flagged: false`). | Sederhana dan sesuai dengan cara posisi dipakai (titik pusat). | Rasio overlap kotak dengan region di atas ambang. |
| D-A04 | Indeks frame = nomor frame XML (mulai 1). | Sama dengan nama berkas citra (`img00001.jpg`) dan penghitung frame tracker. | Indeks mulai 0. |
| D-A05 | Trajektori dipecah setiap kali nomor frame satu ID tidak berurutan. Panjang track = jumlah frame segmen. | Brief §3 langkah 2. Cek data: tidak ada ID yang terputus di 60 XML latih+validasi, jadi segmen = kendaraan. | Mengisi celah anotasi dengan interpolasi. |
| D-A06 | Garis hitung: baris citra (langkah 1 px) di rentang 30–70% tinggi citra yang dilintasi ID kendaraan terbanyak. Lintasan = pusat kotak berpindah sisi di antara dua frame berurutan; titik lintas x diinterpolasi linear, dan lintasan di dalam ignored region tidak dihitung. Seri dipecah dengan baris terdekat ke tengah rentang, lalu y terkecil. | Brief §7 tidak mengatur cara menghitung lintasan dan seri. | Garis di tengah citra; menghitung lintasan berdasarkan kotak, bukan titik pusat. |
| D-A07 | Umur saat melintas = frame lintasan pertama dikurangi frame awal segmen GT. | Mendekati umur track di tracker (track lahir saat kendaraan pertama terdeteksi). | Umur sejak kendaraan masuk area citra. |
| D-A08 | Statistik Fase A hanya untuk latih dan validasi. Data uji tidak dibaca. | Brief aturan 1: data uji tidak dipakai sama sekali sebelum evaluasi akhir. | Statistik deskriptif uji dengan `--i-confirm-final-test`. |
| D-A09 | Percepatan nol = selisih kedua cx dan cy keduanya ≤ 0,05 px. | Koordinat XML dibulatkan ke 2 desimal, jadi interpolasi linear tidak menghasilkan nol persis. | Toleransi 0 atau 0,01 px. |
| D-A10 | Versi torch dipatok di Fase C, mengikuti runtime Colab A100. | torch belum terpasang lokal dan belum dipakai di Fase A. | Patok sekarang ke versi terbaru. |
| D-A11 | Ukuran citra dibaca dari citra pertama tiap sekuens, bukan ditulis di config. | Menghindari angka yang ditulis tangan. | Konstanta 960×540 di config. |
| D-A12 | Frame tanpa anotasi dibagi tiga kelas per sekuens: (a) di luar rentang XML dipotong ke rentang XML di semua tahap (mask, RM1, RM2); (b) frame di XML tanpa target tetap dipakai; (c) frame hilang di tengah rentang XML hanya dilaporkan (`reports/phase_a/frame_coverage.md`), kebijakan belum diputuskan. | Keputusan peneliti (2026-12-08). Latih+validasi: a = 284 frame (MVI_39811), b = 0, c = 1.422 frame di 12 sekuens (validasi: MVI_39781, MVI_39931, MVI_40152). | Memotong semua frame tanpa GT; memperlakukan (c) sebagai frame hilang di simulator. |
