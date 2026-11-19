# Demo Deteksi Kursi

Demo Streamlit untuk `weights.pt` milik proyek ini. Model YOLO26s mendeteksi dua kelas:

- `EmptyChair`: kursi kosong.
- `OccupiedChair`: kursi terisi.

## Menjalankan di Windows

Klik dua kali **run.bat**. Pada penggunaan pertama, launcher membuat `.venv` dengan Python 3.12 dan memasang dependensi. Instalasi awal memerlukan internet. Setelah server aktif, buka **http://localhost:8501**. Biarkan jendela terminal terbuka; tekan `Ctrl+C` untuk menghentikan server.

Alternatif dari PowerShell atau Command Prompt:

```powershell
cd "C:\Hermes PlaySpace\Streamlitkursi"
py -3.12 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m streamlit run app.py --server.address 127.0.0.1
```

Jika dependensi sudah terpasang, cukup jalankan perintah terakhir. Bila port 8501 sedang dipakai, tambahkan `--server.port 8502` dan buka port tersebut.

## Menyimpan ke GitHub dan menjalankan hasil clone

`.gitignore` mengecualikan virtual environment, cache Python, hasil proses `runs/`, log, file `.env`, dan `.streamlit/secrets.toml`. Simpan kode, `requirements.txt`, `run.bat`, `.streamlit/config.toml`, pengujian, README, dan `.gitignore` di repository.

`weights.pt` sengaja tetap disertakan karena diperlukan aplikasi dan ukurannya sekitar 20 MB. Jika model tidak ingin dibagikan, tambahkan `/weights.pt` ke `.gitignore`; setiap pengguna harus menyediakan bobot tersebut sendiri di sebelah `app.py` sebelum menjalankan demo. Hindari commit berulang bobot hasil training yang besar karena versi sebelumnya tetap berada dalam riwayat Git.

Setelah repository di-clone pada Windows, pastikan Python 3.12 terpasang, buka folder hasil clone, lalu klik dua kali **run.bat**. Launcher otomatis membuat ulang `.venv` dan memasang dependensi; folder `.venv` dari komputer pembuat tidak perlu diunggah. Tunggu server aktif, lalu buka **http://localhost:8501**. Proses ini sama dengan menjalankan demo sekarang.

Push ke GitHub menyimpan kode dan model. Untuk menyediakan demo yang bisa diakses publik lewat URL, diperlukan deployment terpisah, misalnya ke Streamlit Community Cloud.

## Menggunakan demo

1. Unggah foto JPG, PNG, atau WebP, atau pilih Kamera dan ambil satu foto.
2. Atur confidence minimum dan resolusi inferensi. Awali dengan 0.25 dan 640.
3. Klik **Jalankan deteksi**.
4. Periksa bounding box, jumlah kursi kosong/terisi, dan persentase keterisian.
5. Unduh gambar hasil PNG atau data deteksi CSV.

Confidence disimpan dalam CSV sebagai angka 0 sampai 1. Koordinat `x1`, `y1`, `x2`, `y2` memakai piksel gambar setelah orientasi EXIF dinormalisasi. Warna hijau menandai kursi kosong, cokelat menandai kursi terisi. Mengganti gambar atau pengaturan menghapus hasil lama sampai deteksi dijalankan kembali.

## Batasan

- Input gambar maksimal 20 MB dan 24 megapiksel.
- Kamera mengambil foto tunggal, bukan video langsung.
- Persentase keterisian dihitung dari kursi yang berhasil terdeteksi, bukan kapasitas ruangan sebenarnya.
- Waktu proses meliputi inferensi dan konversi deteksi; pemuatan awal model terpisah. CPU dipilih secara default. Opsi Otomatis memakai CUDA jika tersedia pada instalasi PyTorch.
- Inferensi berjalan lokal, tanpa mengunggah gambar ke layanan AI. Aplikasi menyimpan gambar dan hasil sementara di memori sesi, bukan sebagai arsip di disk. Server hanya mendengarkan `127.0.0.1` secara default.
- Hanya gunakan bobot `.pt` yang dipercaya. Aplikasi membaca `weights.pt` lokal dan tidak menerima unggahan model dari browser.
- Hasil ini prediksi model, bukan pengukuran akurasi. Uji dengan foto dari kondisi penggunaan sebenarnya.

## Pengujian

```powershell
.venv\Scripts\python.exe -m unittest discover -s tests -v
.venv\Scripts\python.exe -m compileall -q app.py inference.py tests
.venv\Scripts\python.exe -m pip check
```

Pengujian mencakup validasi gambar, orientasi, transparansi, ekspor CSV/PNG, perhitungan deteksi, serta alur Streamlit yang benar-benar memuat `weights.pt` dan menjalankan inferensi CPU pada gambar uji sintetis. Gambar sintetis hanya memeriksa bahwa jalur inferensi bekerja, bukan akurasi model.

## Berkas

- `app.py`: antarmuka Streamlit, state hasil, dan cache model.
- `inference.py`: validasi input, inferensi, anotasi, dan ekspor.
- `weights.pt`: bobot asli model, tidak diubah.
- `requirements.txt`: dependensi, dengan versi Ultralytics yang cocok dengan metadata checkpoint.
- `.streamlit/config.toml`: tema dan pengaturan server lokal.
- `run.bat`: launcher Windows.
- `tests/test_demo.py`: pengujian offline.
