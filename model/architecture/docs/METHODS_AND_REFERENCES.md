# Asal keputusan metodologi dan cara menjelaskannya

Dokumen ini membedakan landasan konsep dari bukti konfigurasi proyek. Sumber primer menerangkan prinsip arsitektur, optimizer, dataset, atau runtime; pilihan spesifik resep pelatihan final dipertanggungjawabkan melalui kode frozen dan riwayat eksplorasi.

## Tiga lapisan bukti

1. **Konsep dari literatur.** Residual learning [He et al.](https://arxiv.org/abs/1512.03385), inverted residual/linear bottleneck [Sandler et al.](https://arxiv.org/abs/1801.04381), LSTM [Hochreiter dan Schmidhuber](https://doi.org/10.1162/neco.1997.9.8.1735), dan AdamW [Loshchilov dan Hutter](https://arxiv.org/abs/1711.05101) adalah landasan prinsip. Tidak satu pun sumber tersebut menetapkan dosis source BBB resep pelatihan final.
2. **Adaptasi implementasi.** Conv1D/depthwise 1D, stem/pooling, dua layer LSTM 64 unit, dropout, format input dan backend TensorFlow adalah implementasi berversi. Builder aktual serta manifest menentukan apa yang dijalankan; angka parameter model citra tidak disalin sebagai angka parameter ECG.
3. **Pilihan eksploratif proyek.** Pool 7459, incomplete RBBB 35% dari paparan RBBB, normalisasi statistik source, tanpa filter tambahan, augmentasi training, batch 32 FP32, LR 3e-4, early stopping F1, dan budget epoch berasal protokol/eksplorasi proyek yang dipertahankan. Landasan akademisnya adalah alasan eksplorasi, pembanding, bukti semua seed, keterbatasan, serta reproduksi yang transparan; bukan kutipan paper yang dibuat seolah-olah memerintahkan nilai tersebut.

## Data, label, dan cohort

- [PTB-XL, paper dataset](https://doi.org/10.1038/s41597-020-0495-6) menjelaskan waveform/metadata dan fold. [Rilis 1.0.3](https://physionet.org/content/ptb-xl/1.0.3/) merupakan versi input yang dipakai. Pemilihan tiga kelas, Lead I, eligibility, dan cohort proyek tetap harus dirujuk ke manifest audited; jumlah record paper bukan denominator hasil proyek.
- [Liu et al., SPH](https://doi.org/10.1038/s41597-022-01403-5) dan [rilis v1](https://doi.org/10.6084/m9.figshare.17912444.v1) mendasari provenance dataset Shandong Provincial Hospital. [Mapping resmi](https://doi.org/10.6084/m9.figshare.19738468.v1) mendasari penafsiran kode native; tidak mengizinkan relabel berdasarkan model.
- [Rilis Challenge 2020](https://physionet.org/content/challenge-2020/1.0.2/) dan [paper](https://doi.org/10.1088/1361-6579/abc960) menjelaskan sumber CPSC2018 dalam rilis tersebut. CPSC-Extra tidak otomatis menjadi anggota cohort CPSC utama. Subtype complete/incomplete tidak ditebak bila sumber tidak memberikannya.
- Keanggotaan, urutan, label native, pasien, fold, mask utama/keluarga, ledger QC/deduplikasi, dan receipt pemulihan raw berasal artefak historis yang dibawa sebagai input. Reproduksi menjelaskan bagian yang digunakan kembali ini; tidak mengklaim seluruh adjudikasi klinis diulang secara independen.

## Tabel klaim yang diperbolehkan

| Pernyataan | Status dan bentuk yang tepat |
|---|---|
| "ResNet memakai residual connection." | Konsep didukung paper asli; detail builder ECG tetap rujuk kode. |
| "MobileNetV2 ini memakai operasi 1D." | Klaim implementasi yang diperiksa melalui layer/builder, bukan bukti memakai model citra langsung. |
| "LSTM2×64 adalah konfigurasi yang diuji." | Benar sebagai konfigurasi proyek; bukan satu-satunya atau optimum seluruh keluarga LSTM. |
| "Normalisasi statistik source, tanpa filter tambahan, dan augmentasi training dipertahankan karena evaluasi teknis dan eksplorasi sebelum reproduksi." | Klaim berbasis riwayat eksperimen. Cantumkan pembanding, seed, variasi, dan batas buktinya. |
| "Resep pelatihan final dengan paparan incomplete RBBB 35% dipilih setelah eksplorasi." | Benar. Tidak diubah menjadi "paper membuktikan 35% terbaik". |
| "Semua model memakai data dan aturan training bersama." | Benar setelah manifest/acceptance lulus; tidak menghapus fakta resep dikembangkan terutama melalui ResNet. |
| "VM berhasil mereproduksi metode." | Berdasarkan penerimaan data, pipeline,15 training baru, evaluasi, parity dan provenance; tidak mensyaratkan skor bitwise identik. |
| "Skor target membuktikan validasi buta atau klinis." | Tidak didukung. Target telah terpapar adaptif dan tidak ada studi klinis prospektif. |

## Environment bukan hipotesis baru

[TensorFlow](https://www.tensorflow.org/guide/gpu) mendokumentasikan batas allocator GPU, sedangkan [Docker](https://docs.docker.com/engine/containers/resource_constraints/) mendokumentasikan batas CPU/RAM. Batas 4 CPU,8 GiB RAM, dan 6144 MiB GPU dipilih sebagai kebijakan operasional konservatif untuk VM bersama; bukan hyperparameter yang dioptimalkan memakai skor target. Perubahan GPU dapat memengaruhi numerik/timing sehingga environment direkam, tetapi batch/presisi/metode tidak diubah untuk mengejar hasil.

## Cara menulis pada skripsi

"Arsitektur diadaptasi dari prinsip residual learning, inverted residual, dan LSTM. Konfigurasi implementasi serta resep source pelatihan final ditetapkan setelah rangkaian eksperimen eksploratif terdahulu, kemudian dibekukan untuk reproduksi tiga arsitektur dengan lima seed pada VM. Seluruh seed dilaporkan. Data target tidak digunakan selama retraining untuk memilih checkpoint atau menyesuaikan threshold, tetapi target telah digunakan pada proses eksplorasi terdahulu sehingga hasilnya tidak diposisikan sebagai validasi target buta."
