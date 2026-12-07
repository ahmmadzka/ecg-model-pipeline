# Pemeriksaan rilis eksplorasi arsitektur

Bukti sebelum publikasi menggunakan laptop pengembangan, November 2026.

- Ketujuh model dibangun dengan TensorFlow di WSL. Jumlah parameter aktual sesuai seluruh entri configs/architecture_study.json, termasuk LSTM 2×560 (3.771.603) dan 3×432 (3.740.691).
- Uji controller mencakup ranking, tie, 14 identitas unik, pengulangan controller, penolakan perubahan finalis, serta asal dan identitas acuan VM.
- Uji runtime mencakup lock, ledger append-first dan pemulihan admission, guard resource, pause dan resume. Uji data menggunakan fixture, termasuk validasi arsip dan pembangunan kembali cache.
- Tiga uji penerimaan numerik CPU berjalan dengan environment penelitian di WSL. Uji ekspor–impor terpisah menggunakan arsip sintetis 14 entri, memuat ulang semua 14 model, membandingkan probabilitas 773 masukan per model, dan menolak arsip dengan byte tambahan.
- Cek sintaks Bash, konfigurasi Compose CDI, serta checksum arsip transfer dilakukan lokal.

Penerimaan fisik pada GPU lab dicatat oleh tools/preflight.sh. Putus SSH, akses CDI, limit cgroup saat container berjalan, kecukupan memori RTX 4070 SUPER serta lama training sesungguhnya memerlukan VM lab. Bukti fixture dan pembentukan model lokal tidak menandakan bahwa training penelitian telah selesai.
