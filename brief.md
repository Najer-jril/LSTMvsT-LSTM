# Brief v2: Bangun Ulang Bersih (RM1 + RM2 + Prototipe)

> Brief ini untuk Claude Code. Bahasanya sengaja dibuat sederhana, seperti komentar di sel notebook.
> Acuan utama tetap proposal revisi. Setiap hal yang berbeda dari proposal ditandai **[DEVIASI]**.

---

## 0. Cerita singkatnya

Kita membangun ulang semuanya dari nol di **repo baru**, supaya bersih.
Repo lama tidak dihapus. Repo lama diberi tag `archive/v1-2026-12-08`, lalu dijadikan arsip read-only.

Tujuan penelitian:
- **RM1:** menguji model gerak mana yang paling akurat mengisi posisi kendaraan selama frame hilang.
  Yang dibandingkan ada empat: LSTM, T-LSTM, CV sadar celah, dan KF sadar celah.
  Metriknya ADE dan FDE ternormalisasi.
- **RM2:** menguji pengaruh penyambungan trajektori terhadap ID kendaraan dan hasil penghitungan.
  Fokusnya LSTM vs T-LSTM, ByteTrack bawaan vs LSTM, dan ByteTrack bawaan vs T-LSTM.
  Semuanya dibungkus dalam prototipe.
- **Besok (presentasi Viskom):** yang ditunjukkan langsung **prototipenya**, tanpa PPT.
  Semua angka yang tampil berasal dari **data validasi** dan diberi label "hasil awal".

---

## 1. Aturan yang tidak boleh dilanggar

```text
# 1. Data uji (40 sekuens) TIDAK BOLEH dipakai untuk memilih atau menyetel apa pun.
#    Data uji hanya dibaca oleh skrip evaluasi akhir yang dikunci dengan flag
#    --i-confirm-final-test. Untuk besok, data uji TIDAK dipakai sama sekali.
# 2. Semua pemilihan model dan penyetelan hanya memakai data validasi (10 sekuens).
# 3. Semua model memakai mask, seed, kumpulan celah, deteksi tersimpan, penghitung frame,
#    dan batas hapus track yang sama. Ini supaya perbandingannya adil.
# 4. Semua angka dan pengaturan disimpan di file YAML. Tidak ada angka yang ditulis
#    langsung di dalam kode.
# 5. Setiap run menyimpan: salinan config, versi pustaka, commit hash, dan nama GPU.
# 6. Setiap keputusan yang tidak diatur proposal ditulis di DECISIONS.md, dengan format:
#    Keputusan | Alasan | Alternatif.
# 7. Kode dan komentar kode dalam bahasa Inggris. Penjelasan untuk saya dalam bahasa Indonesia.
# 8. Di akhir setiap fase, BERHENTI dan laporkan hasilnya. Jangan langsung lanjut ke fase berikutnya.
```

---

## 2. Struktur repo baru (dibuat sederhana)

```text
tatrack-v2/
  configs/            # semua YAML: data, simulator, motion, track, select, detector
  src/tatrack/
    data/             # baca XML, split, statistik, jendela latih
    sim/              # simulator mask kehilangan frame
    motion/           # CV, KF, LSTM, T-LSTM (satu interface: predict(history, steps))
    train/            # loop pelatihan
    rm1/              # evaluasi celah RM1, seleksi, grafik
    track/            # ByteTrack + 5 model gerak + garis hitung (RM2)
    rm2/              # jalankan tracker, metrik, grafik
    viz/              # semua grafik (tema yang sama untuk semua gambar)
  prototype/          # FE + BE lama disalin ke sini, lalu disesuaikan
  notebooks/          # hanya memanggil CLI, isinya komentar per langkah
  tests/
  DECISIONS.md, README.md, requirements.txt (versi dipatok)
```

Versi Ultralytics dipatok di **8.4.194**, sama dengan versi saat melatih detektor YOLO26n.

---

## 3. Data dan split

```text
# Split diambil dari split detektor, supaya detektor, RM1, dan RM2 memakai split yang sama.
# Sumber: data/exp4/splits_pilot.json
#   sha256 = 51a937873887e2a563d32f1530fc82bbb1c48c1ee4f5fc94b411f372f08e80f9
# Isi: 50 latih / 10 validasi (distratifikasi menurut cuaca, seed 42) / 40 uji (set uji resmi).
# Pipeline wajib MENOLAK jalan kalau daftar sekuens tidak cocok dengan file split ini.
# Pipeline juga mengecek: gabungan latih + validasi = isi folder DETRAC-Train-Annotations-XML,
# dan uji = isi folder DETRAC-Test-Annotations-XML.
```

Daftar sekuens lengkap ada di file split. Salin persis ke `configs/data.yaml`.

**Persiapan data:**
1. Baca XML. Ambil titik pusat (cx, cy) dan tinggi h per kendaraan per frame.
2. Trajektori yang anotasinya terputus dipecah menjadi trajektori terpisah.
3. Kotak di ignored region diberi tanda (flag), tidak dibuang. Apakah dibuang atau tidak diatur di config.
4. **Statistik wajib dihitung ULANG dengan split ini** (audit TD-001). Tabel lama di bawah dibuat dengan split yang berbeda, jadi hanya boleh dipakai sebagai gambaran:

| | Latih | Validasi | Uji |
|---|---|---|---|
| Median panjang track (frame) | 71 | 96 | 166 |
| Track < 75 frame | 51,8% | 39,1% | 11,1% |
| Track < 150 frame | 88,1% | 81,9% | 43,6% |

5. Laporan statistik berisi:
   - sebaran panjang track;
   - persen track ≥ H+F untuk setiap konfigurasi H/F;
   - jumlah jendela latih per konfigurasi;
   - persen kendaraan yang melintasi garis hitung saat umur track masih < 25, < 50, dan < 75 frame.

**Pelajaran dari v1 yang dibawa:**
- GT UA-DETRAC kemungkinan diinterpolasi linear. Sekitar 59–80% langkah punya percepatan nol, dengan median rangkaian 4 frame. Pola ini menguntungkan CV dan KF.
- Karena itu, setiap celah diberi label "di dalam segmen linear" atau "melewati titik belok", lalu hasil dilaporkan per label.

---

## 4. Simulator kehilangan frame (§3.3.4, Tabel 3.7). Tidak ada perubahan.

```text
# Mask: 1 = frame diterima, 0 = frame hilang. Mask berlaku untuk semua kendaraan dalam sekuens.
# Frame pertama setiap sekuens SELALU diterima.
```

| Tingkat | Seragam | Acak (5 seed) | Berkelompok GE (5 seed) |
|---|---|---|---|
| Ringan | 10 fps (L 60%) | L = 5% **[cadangan]** | L = 5%, b̄ = 2 **[cadangan]** |
| Sedang | 8 fps (L 68%) | L = 10% | L = 10%, b̄ = 5 (p = 0,0222, r = 0,20) |
| Berat | 6 fps (L 76%) | L = 20% | L = 20%, b̄ = 10 (p = 0,025, r = 0,10) |

- **Pola seragam:** frame yang diterima ke-j berindeks floor(j·25/f_u). Hitung dengan pecahan (fraction) supaya tidak ada galat float.
- **Pola berkelompok (Gilbert–Elliott):** r = 1/b̄, p = L/[b̄(1−L)]. Keadaan awal diambil dari distribusi stasioner.
- **Tingkat ringan** memakai nilai cadangan (L 5%, b̄ 2) karena studi pendahuluan belum ada. **[DEVIASI: dicatat, tidak perlu persetujuan dospem]**
- Seed diturunkan per sekuens (`SeedSequence`), sehingga hasilnya tidak bergantung pada urutan proses.
- **Verifikasi:** L dan b̄ empiris per tingkat dan per seed dibandingkan dengan target. Buat juga histogram panjang celah k dengan bin 1–2, 3–9, 10–25, dan > 25.

---

## 5. Model gerak

### 5.1 Konfigurasi panjang riwayat (H) dan horizon (F) **[DEVIASI: perlu persetujuan dospem]**

Proposal menetapkan H = 75 dan F = 75 (Tabel 3.5/3.8). Distribusi panjang track timpang, jadi kita coba 9 kombinasi berikut:

| H \ F | 25 | 50 | 75 |
|---|---|---|---|
| 25 | ✓ | ✓ | ✓ |
| 50 | ✓ | ✓ | ✓ |
| 75 | ✓ | ✓ | ✓ (sesuai proposal) |

```text
# Jendela latih = H + F frame, digeser setiap 5 frame. Hanya diambil dari track
# yang panjangnya >= H + F.
# Kenapa F juga divariasikan: loss MSE dihitung pada F langkah. Dengan F yang pendek,
# model fokus ke langkah-langkah awal, padahal langkah awal inilah yang paling sering
# dipakai saat celah pendek.
```

**Aturan kalau celah lebih panjang dari horizon (k+1 > F):**

```text
# Seluruh celah itu diserahkan ke KF sadar celah (cadangan) dan dicatat sebagai "fallback_F".
# Track yang umurnya < H frame juga memakai KF sadar celah, dicatat sebagai "fallback_H"
# (aturan cadangan di §3.3.6).
# Proporsi celah yang ditangani model vs cadangan WAJIB dilaporkan (audit).
# Batas hapus track tetap 75 frame untuk SEMUA konfigurasi.
```

### 5.2 LSTM dan T-LSTM (Tabel 3.8, Pers. 3.3)

```text
# Encoder: 2 lapis, hidden 64.
#   - LSTM: masukan (x̃, ỹ, observed). observed = 1 kalau TRACK ITU punya observasi pada
#     langkah tersebut, 0 kalau langkahnya diisi forward-fill.
#   - T-LSTM: masukan hanya observasi nyata, ditambah k_t (jumlah frame tanpa observasi
#     sebelum observasi ini). Memori jangka pendek dikalikan g(k_t).
#     g = 1/(k+1) ("inv") atau g = 1/ln(e+k) ("log"). Bentuk g dipilih di validasi.
# Decoder: 1 lapis LSTMCell + Linear, AUTOREGRESIF sebanyak F langkah, dimulai dari posisi
#   observasi terakhir.
#   RESIDUAL: posisi berikutnya = posisi sebelumnya + perpindahan.
#   (Pelajaran v1: tanpa residual, galat di langkah 1 besar dan makin buruk kalau H makin panjang.)
# State awal decoder = (h, c) dari lapis teratas encoder. Tanpa teacher forcing.
# Posisi dibuat relatif terhadap titik pertama jendela, lalu dibagi sigma_n.
#   sigma_n = satu angka (simpangan baku gabungan x dan y), dihitung dari data latih per H.
# Pelatihan: MSE atas F langkah, Adam lr 1e-3, batch 256, maksimal 100 epoch,
#   early stopping patience 10, gradient clipping 1.0.
# Augmentasi (50:50):
#   - acak: p_miss ~ U(0; 0,5)
#   - Gilbert–Elliott: L ~ U(0; 0,5), b̄ ~ U(1; 15)
#   Titik pertama dan terakhir jendela riwayat tidak pernah dihapus.
#   Mask validasi dibuat sekali dengan seed tetap, lalu dipakai ulang setiap epoch.
# Checkpoint last.pt dan best.pt disimpan ke Drive setiap epoch (bisa --resume).
```

Total run: LSTM 9 + T-LSTM 18 (9 kombinasi × 2 bentuk g) = **27 run**.

**Urutan prioritas untuk besok:**
1. LSTM 9 run dan T-LSTM-log 9 run.
2. T-LSTM-inv 9 run menyusul.

Kalau T-LSTM-inv belum selesai saat seleksi, catat bahwa seleksi bentuk g belum lengkap.

### 5.3 Baseline linear (§3.3.5)

```text
# CV sadar celah: kecepatan dari regresi least squares atas w observasi terakhir,
#   lalu maju k+1 langkah. Grid w = {2, 3, 5, 10, 15, 25, 50, 75}.
# KF sadar celah: KF ByteTrack yang langkah predict-nya dijalankan k+1 kali.
#   Noise proses Q dikalikan q_scale. Grid q = {0,125 ... 1024}, kelipatan 2.
#   (v1: optimum q ada di ujung grid, tetapi kurvanya sudah datar.)
# Interpolasi linear: hanya dipakai sebagai acuan offline, tidak ikut uji statistik.
```

---

## 6. RM1: evaluasi celah (§3.5.1)

```text
# Masukan: trajektori GT yang diberi mask simulator (9 kombinasi pola x tingkat).
# Celah = rangkaian frame bermask 0 selama trajektori masih ada.
#   Celah diapit oleh observasi terakhir t_l dan frame sesudah celah t_l+k+1 (diterima, GT ada).
#
# KUMPULAN CELAH YANG SAMA untuk semua kandidat dan semua model:
#   - riwayat >= 75 frame (H terbesar), dan
#   - k+1 <= 75.
# Setiap kandidat dinilai "apa adanya saat dipakai" (as-deployed): kalau k+1 > F,
# celah ditangani cadangan KF, sama seperti nanti di tracker.
# Cakupan juga dilaporkan terpisah: berapa persen celah yang punya riwayat >= H untuk
# setiap nilai H.
#
# Metrik per celah:
#   ADE_n = rata-rata galat di langkah 1..k, dibagi tinggi kotak GT
#   FDE_n = galat di langkah k+1, dibagi tinggi kotak GT
#   (versi piksel juga disimpan)
# Agregasi: median per sekuens -> rata-rata atas 5 seed -> rata-rata atas 10 sekuens
#   dan 9 kondisi.
```

**Metrik seleksi** ditetapkan sebelum melihat hasil: ADE_n sesuai agregasi di atas. Yang dipilih:
- CV: w terbaik
- KF: q terbaik
- LSTM: kombinasi (H, F) terbaik
- T-LSTM: kombinasi (H, F, g) terbaik

Hasil seleksi ditulis ke `configs/selected.yaml`, yang **disimpan ke Drive dan di-commit**.

**Evaluasi akhir data uji** (nanti, setelah dospem setuju soal H/F): skrip terkunci. Uji statistiknya Wilcoxon per sekuens dengan koreksi Holm, terdiri atas 5 pasangan:
- LSTM vs CV, LSTM vs KF
- T-LSTM vs CV, T-LSTM vs KF
- LSTM vs T-LSTM

Lima pasangan × 9 kondisi = 45 uji, terpisah untuk ADE_n dan FDE_n (§3.5.3).

### 6.1 Visualisasi RM1 (tema yang sama, judul jelas, label "Validasi — hasil awal")

1. **Peta panas H × F:** ADE_n untuk LSTM dan T-LSTM berdampingan, dengan angka di setiap sel. Sel terbaik diberi tanda.
2. **Papan skor 3 × 3:** satu panel per pola × tingkat. Setiap panel menampilkan ADE_n keempat model sebagai titik + interval antar-sekuens, ditambah garis acuan interpolasi linear.
3. **Galat vs panjang celah k:** garis per model untuk bin k 1–2, 3–9, 10–25, > 25. Jumlah celah per bin ditulis di bawah grafik.
4. **Galat per langkah prediksi** (1..F) untuk keempat model.
5. **Galeri contoh trajektori di atas citra asli:** GT (garis utuh), frame hilang (abu-abu), dan prediksi keempat model (warna berbeda, putus-putus). Contohnya mencakup gerak lurus, belok, berhenti, satu celah pendek, dan satu celah panjang.
6. **Batang bertumpuk proporsi celah:** ditangani model, `fallback_H`, dan `fallback_F`, per kandidat.
7. **Segmen linear vs titik belok:** ADE_n per model untuk kedua label (temuan soal GT terinterpolasi).
8. **Laporan HTML interaktif** (satu file) yang menggabungkan grafik 1–7, dengan filter pola, tingkat, dan model. Laporan ini juga dipakai halaman "Hasil RM1" di prototipe.

---

## 7. RM2: tracker dan penghitungan (§3.3.6, §3.5.2)

```text
# Deteksi: YOLO26n dijalankan SEKALI per sekuens pada semua frame. Deteksi mentah
#   (conf >= 0,01) disimpan ke Drive.
#   Hash bobot detektor dicek setiap kali dipakai.
#   Untuk besok: cache deteksi 10 sekuens validasi saja.
# Tracker: turunan BYTETracker (Ultralytics 8.4.194).
#   - Penghitung frame memakai indeks frame asli. Frame bermask 0 tidak memanggil tracker.
#   - Batas hapus track 75 frame, dicek SEBELUM asosiasi (v1: D-98).
#   - Bug v1 yang harus dihindari: merge_track_pools tidak boleh menyisakan track lama
#     di daftar lost.
#   - Model gerak hanya mengganti POSISI. Ukuran kotak tetap dari KF.
#   - Posisi isian (frame hilang) dipakai untuk asosiasi dan garis hitung, tetapi tidak
#     ditulis ke output dan tidak masuk ke riwayat model.
#   - LSTM/T-LSTM: riwayat per track, inferensi batch per frame. Cadangan KF dipakai
#     kalau umur track < H atau k+1 > F.
#     Test wajib: prediksi di tracker == prediksi di evaluator RM1 pada riwayat yang sama.
# Garis hitung: satu garis horizontal per sekuens, ditentukan dari GT (baris citra yang
#   paling banyak dilintasi, di rentang 30–70% tinggi citra, di luar ignored region).
#   Setiap ID dihitung satu kali. Posisi isian ikut dihitung.
# Metrik: IDF1, IDSW, Frag (TrackEval, IoU 0,5, hanya frame yang diterima), C, Ĉ,
#   E%, ΔC bertanda, jumlah hitungan yang dipicu posisi isian, dan berapa di antaranya
#   pada track yang tidak pernah tersambung kembali (audit TD-005).
```

**Konfigurasi yang dijalankan.** Proposal menetapkan lima: bawaan, CV, KF, LSTM, T-LSTM. Kelimanya tetap dijalankan karena biayanya murah.

**Fokus laporan:**
- LSTM vs T-LSTM
- bawaan vs LSTM
- bawaan vs T-LSTM

**Pasangan lain dari proposal** (LSTM/T-LSTM vs CV dan vs KF) tetap dihitung dan dilaporkan. **[CATATAN: kalau pasangan vs KF/CV dibuang, itu DEVIASI, dan pertanyaan "apa kontribusi LSTM dibanding KF sadar celah?" (TD-003) tidak terjawab.]**

### 7.1 Visualisasi RM2

1. **Papan skor:** IDF1, IDSW, Frag, dan ΔC per konfigurasi, untuk 9 kondisi plus L = 0.
2. **ΔC bertanda:** batang divergen (kurang hitung vs lebih hitung).
3. **Asal hitungan:** observasi nyata, posisi isian yang tersambung kembali, dan posisi isian yang tidak tersambung kembali.
4. **IDSW vs panjang celah k.**

---

## 8. Prototipe (untuk presentasi besok)

```text
# FE dan BE lama disalin ke prototype/. JANGAN menebak strukturnya; tanyakan path-nya ke saya.
# BE memanggil modul tatrack (track/ + motion/). Logika tracker tidak disalin ke BE.
```

**Halaman yang dibutuhkan:**
1. **Demo dua panel** (§3.4):
   - Pilih sekuens validasi, pola, tingkat, dan seed mask, lalu pilih panel kiri dan kanan (bawaan / KF / LSTM / T-LSTM).
   - Video dua panel. Frame hilang digelapkan dan diberi label. Posisi isian digambar putus-putus.
   - Ada garis hitung, penghitung per panel, dan lini waktu frame diterima/hilang.
   - Di bawah video tampil IDSW, Frag, Ĉ/C, dan ΔC per panel.
2. **Unggah video** (sesuai §3.4): mask disimulasikan, dan hanya ditampilkan perbandingan kualitatif karena video unggahan tidak punya GT.
3. **Hasil RM1:** menampilkan laporan HTML interaktif dari bagian 6.1.

```text
# Supaya demo lancar besok: hasil untuk kombinasi (sekuens, mask, model) yang akan
# ditunjukkan dihitung lebih dulu dan disimpan (cache). Prototipe tinggal memutarnya.
# Pemrosesan langsung tetap tersedia, tapi bukan andalan untuk presentasi.
```

---

## 9. Urutan kerja dan target waktu (perkiraan)

| Fase | Isi | Di mana | Perkiraan |
|---|---|---|---|
| A | Repo baru, config, data + split + statistik ulang, test | Lokal | 1–1,5 jam |
| B | Simulator + verifikasi | Lokal | 30–45 menit |
| C | Model + jendela H/F + augmentasi + test | Lokal | 1,5 jam |
| D | Latih 27 run (paralel 3–4) | Colab A100 | 3–5 jam (T-LSTM-inv boleh menyusul) |
| E | Evaluator RM1 + CV/KF + seleksi + grafik + HTML | Lokal → Colab | 2 jam |
| F | Cache deteksi validasi + tracker + garis hitung + integrasi LSTM/T-LSTM | Lokal → Colab | 3–4 jam (**paling berisiko**) |
| G | Prototipe: salin FE/BE, sambungkan, cache demo | Lokal | 2–3 jam |

**Kalau waktu tidak cukup, potong dengan urutan ini:**
1. T-LSTM-inv
2. Halaman unggah video
3. Grafik 7

Demo dua panel dan halaman RM1 **jangan dipotong**.

**Rencana cadangan kalau integrasi LSTM ke tracker belum lulus test konsistensi:** panel kanan demo memakai KF sadar celah, disebut "penyambungan sadar celah". Jangan menyebutnya LSTM.

---

## 10. Daftar deviasi untuk dospem

| Keputusan | Terdampak | Perlu persetujuan dospem? |
|---|---|---|
| Variasi H dan F (9 kombinasi), tidak hanya 75/75 | Tabel 3.5/3.8, §3.3.2, §3.3.6, §3.5.1, Batasan 8 | **Ya** |
| Cadangan KF untuk celah k+1 > F | §3.3.6 | **Ya** (mengikuti keputusan H/F) |
| Tingkat ringan memakai nilai cadangan | §3.3.1, Tabel 3.7 | Tidak, cukup diberi tahu |
| Split = split detektor (validasi distratifikasi cuaca) | §3.2.3 | Tidak, cukup diberi tahu (justru menyelaraskan dengan §3.3.3) |
| Decoder residual, gradient clipping | Tabel 3.8 (klarifikasi) | Lapor |
| Batas hapus dicek sebelum asosiasi | §3.3.6 (klarifikasi) | Lapor |
| Grid CV/KF | §3.3.5 | Lapor |
| Fokus laporan RM2 pada 3 pasangan | §3.5.3 | Ya, kalau pasangan lain tidak dilaporkan |