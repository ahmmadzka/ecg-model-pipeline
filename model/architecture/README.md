# Eksplorasi arsitektur ECG di VM lab

Panduan operator untuk training dari inisialisasi acak dengan validasi source PTB-XL. Jalankan perintah sebagai **adzkapunya**. Satu proses GPU aktif sepanjang antrean. Training berlanjut ketika SSH ditutup. Anggaran 32 jam adalah estimasi. Sesudah reboot, periksa status lalu jalankan resume secara manual.

## Clone dan masukkan data

```bash
mkdir -p ~/skripsi-ecg/{transfer,data,runs,exports}
cd ~/skripsi-ecg
git clone --branch main https://github.com/ahmmadzka/ECG.git repo-explorasi
cd repo-explorasi
git rev-parse HEAD
docker run --rm --device=nvidia.com/gpu=0 ubuntu:24.04 nvidia-smi -L
```

Gunakan salinan **ECG_DATA.tar.gz dan ECG_DATA.tar.gz.sha256** dari paket transfer penelitian. Kirim kedua file ke `~/skripsi-ecg/transfer/` melalui SFTP atau rsync. Paket berisi raw dan referensi. Ukuran arsip 3.419.071.884 byte. SHA-256 resmi tercatat di `configs/data.sha256`. Dataset terpisah dari Git. Cache yang sudah dibangun dan terverifikasi di `~/skripsi-ecg/data/processed` dapat digunakan kembali. Untuk data pada lokasi lain, buat .env dari .env.example lalu isi jalur absolut, UID dan GID operator.

## Siapkan, periksa, mulai

Jalankan satu baris setiap kali. Lanjut setelah tahap sebelumnya berhasil.

```bash
bash tools/prepare.sh
bash tools/preflight.sh
bash tools/start.sh
bash tools/status.sh
```

Prepare membuat .env lokal, memverifikasi rilis, mengimpor data bila diperlukan, membangun image terkunci, lalu memeriksa atau membangun ulang cohort dan preprocessing. Preflight memeriksa runtime Docker CDI, limiter, kecocokan data, jumlah parameter, satu langkah sintetis batch 32 FP32, pemuatan ulang checkpoint dan konversi serta inferensi sintetis TFLite untuk tiap arsitektur. Data evaluasi eksternal tidak memengaruhi pilihan finalis.

Jika preflight berhenti, periksa pesan terminal dan `runs/eksplorasi-arsitektur/PAUSE_STATUS.json`. Untuk jeda resource pada preflight, setelah penyebabnya teratasi jalankan `source tools/study-env.sh`, `study resume-check`, lalu `bash tools/preflight.sh`. Jika tahap persiapan manual berhenti karena resource, gunakan perintah `docker compose run --rm cpu resume-ready` dengan image lock di-load seperti pada panduan manual, kemudian ulangi prepare.

## Yang akan dijalankan

Screening tujuh kandidat dengan seed 20261211: MobileNet α 0,35 dan 0,50 serta LSTM 2×192, 2×256, 2×384, 2×560, 3×432. Setelah seluruh screening selesai, pilih satu kandidat per keluarga berdasarkan skor penuh macro-F1 validasi, CE lebih rendah, parameter lebih sedikit, lalu nama. Daftar dikunci ke FINALISTS.json. Tambahkan dua seed 20261212 dan 20261213 untuk dua finalis. Untuk ResNet18, periksa tiga seed berpasangan pada kampanye VM lama dengan asal, konfigurasi, cohort, paket runtime, dan hash checkpoint yang sesuai. Bila ada beberapa sesi cocok, pilih sumber dengan ECG_BASELINE_SESSION dalam .env. Run yang belum tersedia dilatih dari awal. Ekspor berisi 14 hasil, mencakup 11 pelatihan kandidat dan 0–3 pelatihan acuan.

Cohort training 7.459 record unik, 6.560 paparan tiap epoch, batch 32, validation 773, tiga kelas Normal/LBBB/RBBB. Pemilihan checkpoint mengikuti macro-F1 validation dengan aturan tie dan patience historis. Angka satu seed untuk satu konfigurasi dicatat sebagai hasil eksplorasi. Contoh: apabila 2×560 tidak terpilih sebagai finalis, perbandingan kapasitasnya terhadap ResNet menggunakan satu seed.

## Pemantauan dan pemulihan

```bash
bash tools/status.sh
docker logs --tail 60 ecg-architecture-queue
bash tools/pause.sh
# Setelah worker menjeda dan Anda siap melanjutkan:
bash tools/resume.sh
```

Log per run, history validasi, bobot, pointer checkpoint dan ledger admission ada di `~/skripsi-ecg/runs/eksplorasi-arsitektur/`. Controller menggunakan lock yang sama dengan operasi berat repo pada root output yang sama. Worker baru untuk setiap run. Sisa kapasitas RAM/disk dan suhu dipantau, konfigurasi CPU 4, RAM 8 GiB, swap container 0 dan allocator GPU 6.144 MiB. Bila resource sementara tertekan, antrean menunggu sampai aman 120 detik. Kesalahan training, hasil rusak, atau suhu kritis memerlukan pemeriksaan operator. Pertahankan seed, batch, presisi dan isi checkpoint saat pemulihan. Jangan jalankan dua setup pada root data yang sama secara bersamaan.

## Unduh dan verifikasi model

Saat status COMPLETE, unduh `~/skripsi-ecg/exports/ecg-architecture.zip` dan `ecg-architecture.zip.sha256`. Arsip mencakup 14 model Keras terpilih beserta cek integritas, konfigurasi, history, identitas preprocessing, probabilitas validasi epoch terpilih, ledger dan keputusan finalis. Untuk membuat ulang dari run yang sudah selesai jalankan `bash tools/export.sh`.

Di laptop, clone revisi Git yang sama. Jalankan dengan Python penelitian yang memuat TensorFlow/Keras sesuai requirements-lock.txt. Ganti ketiga argumen dengan jalur aktual:

```bash
python study_archive.py ecg-architecture.zip hasil-impor /lokasi/data/reference
```

Folder tujuan harus baru. Gunakan cache reference netral dari paket data atau direktori processed VM yang telah terverifikasi. Importer memverifikasi checksum arsip, setiap file, identitas evaluator, dan probabilitas validation untuk 773 record dari setiap model sebelum menandai impor lulus. Setelah itu checkpoint .keras dapat dibuka di laptop untuk evaluasi internal dan eksternal, konversi FP32 TFLite, dan uji perangkat. Log-odds, threshold, dan label target tidak digunakan dalam training.

Panduan reproduksi manual lama di docs/MANUAL_BOOK_VM.md menjelaskan metodologi data bersama. Gunakan perintah pada halaman ini untuk antrean eksplorasi.
