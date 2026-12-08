Analisis semua perubahan pada file unstaged di repositori ini (jalankan `git status` dan `git diff` bila diperlukan untuk melihat konteks lengkap perubahan).

### Tugas:
1. Kelompokkan semua file unstaged ke dalam beberapa grup *logical commit* berdasarkan keterkaitan fitur, modul, atau tujuan perubahan.
2. **Aturan Pengelompokan:** Setiap grup **WAJIB berisi minimal 2 file** yang saling berhubungan. Jangan buat grup yang hanya berisi 1 file—jika ada file tunggal, gabungkan ke dalam grup terdekat atau yang paling relevan secara konteks.
3. Untuk setiap grup, sediakan informasi berikut:
   - **Files:** Daftar lengkap *path* file yang masuk ke kelompok tersebut.
   - **Description:** Penjelasan singkat mengenai perubahan utama dalam tepat 1 kalimat.
   - **Commit Message:** Usulan pesan Git commit yang singkat, padat, maksimal 16 kata, dan langsung menjelaskan esensi perubahan (gunakan format Conventional Commits jika sesuai dengan histori repo).

### Aturan Tambahan (Ketat):
- **DILARANG keras** menyertakan trailer atau atribusi seperti `Co-Authored-By:` atau metadata AI lainnya pada usulan pesan commit maupun perintah git yang dihasilkan.
- Pastikan seluruh file unstaged tercakup dan tidak ada file yang terlewat atau terduplikasi di dua grup berbeda.

### Format Output:
Group [Nomor]: [Nama Fitur/Modul]
- Files:
  - path/to/file1
  - path/to/file2
  - path/to/file3
- Description: [Penjelasan singkat perubahan utama dalam 1 kalimat]
- Commit Message: [Pesan commit maksimal 16 kata tanpa trailer seperti "Co-Author-By : ....."]