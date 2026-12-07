# Klasifikasi ECG Sadapan I (Normal operasional, LBBB, RBBB) pada Ponsel Android

Repositori pendamping skripsi Ahmad Adzka Najhan, FILKOM Universitas Brawijaya (2026). Repositori ini menyediakan kode, konfigurasi, manifes, berkas model, dan hasil per seed yang dipakai pada Bab 5–6, sehingga analisis dapat diperiksa ulang (KN‑08).

## Isi
| Folder | Isi |
|---|---|
| `model/architecture/` | ResNet18-1D dan MobileNetV2-1D α0,35: pembentukan kohort, prapemrosesan, pelatihan, konversi TensorFlow Lite, pengukuran ponsel |
| `model/lstm-concat-pool/` | LSTM 2×256 dengan peringkasan rerata + maksimum |
| `model/gru-mobile/` | GRU 2×208 (125 langkah × 8 sampel) |
| `mobile/` | Kode sumber aplikasi Android (mode Batch dan Stream Polar H10) |
| `models/` | Empat berkas TensorFlow Lite FP32 seed 20261211 beserta metadata dan hasil paritas (Tabel 5.7) |
| `results/klasifikasi/` | Metrik per seed pada PTB-XL, SPH, dan CPSC2018 |
| `results/ponsel/` | Ringkasan sesi pengukuran Batch pada Galaxy A24 |
| `results/stream/` | Rekap 16 sesi fisik Polar H10 (per sesi, tanpa sinyal ECG mentah) |
| `analysis/` | Uji berpasangan antar-seed dan skrip verifikasi reproduksi |

Setiap folder model memuat `PROTOCOL.md`, `SOURCE_MANIFEST.json` (SHA-256 setiap berkas kode dan konfigurasi), dan `requirements-lock.txt`.

## Verifikasi cepat (reproduksi analisis)
```bash
python -m venv .venv && . .venv/bin/activate
pip install -r analysis/requirements.txt
python analysis/verifikasi.py
```
Skrip memeriksa SHA-256 keempat model terhadap Tabel 5.7, menghitung ulang rerata ± SB macro-F1 terhadap Tabel 6.7, dan menghitung ulang uji berpasangan terhadap Tabel 6.19. Keluaran yang diharapkan: `HASIL: SEMUA COCOK`.

## Menjalankan ulang pelatihan
Pelatihan ulang memerlukan GPU dan data asli. Unduh PTB-XL 1.0.3, SPH (Liu et al., 2022), dan CPSC2018 (PhysioNet Challenge 2020 1.0.2), lalu ikuti `PROTOCOL.md` dan `requirements-lock.txt` pada folder model. Seed yang dipakai 20261211–20261215.

## Yang tidak disertakan
- Data rekaman PTB-XL, SPH, dan CPSC2018, termasuk paket uji turunan di `mobile/app/src/androidTest/assets`. Unduh dari sumber aslinya.
- Sinyal ECG mentah sesi Polar H10 (data kesehatan subjek).
- Checkpoint Keras dan keluaran build Android.
- Satu dokumen akun VM lab (`docs/AKUN_VM_LAB.md`), sehingga entri berkas itu pada `SOURCE_MANIFEST.json` folder `model/architecture` tidak dapat dicocokkan.

## Batasan
SPH dan CPSC2018 berstatus uji eksternal terbuka. Hasil berlaku untuk Galaxy A24 (Android 16), TensorFlow Lite FP32, dan satu subjek Polar H10. Aplikasi ini bukan perangkat medis.
