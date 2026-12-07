# Buku Panduan Manual Reproduksi Model ECG di VM

Versi 1.1 - 14 November 2026  
Untuk mahasiswa pelaksana dan dosen pembimbing  
Sesi: `pelatihan_ulang_20261113`

Lingkungan resmi adalah **Docker Compose di Ubuntu VM**. Dependensi Python/CUDA pengguna tidak dipasang ke Python sistem bersama. Container memakai driver GPU host yang sudah tersedia; hasil dan data tetap berada pada folder VM sehingga dosen dapat membacanya langsung. Batas container dan pemeriksaan telemetry diperlukan karena Docker saja tidak otomatis membatasi penggunaan resource.

## Cara menggunakan buku ini

Baca alasan suatu tahap sebelum menyalin perintahnya. Jalankan satu perintah, periksa keluarannya, kemudian putuskan sendiri untuk melanjutkan. Buku ini tidak menjalankan seluruh penelitian secara otomatis. Perhitungan batch, validation per epoch, penyimpanan state, dan pemeriksaan integritas berlangsung otomatis di dalam tahap yang Anda mulai.

Perintah ditujukan ke terminal Bash di VM Ubuntu. `--model` menerima `resnet`, `mobilenet`, atau `lstm`; `--dataset` menerima `ptbxl`, `sph`, atau `cpsc2018`. Seed adalah identitas pengacakan, bukan tanggal pelaksanaan. Simpan terminal training di `tmux` agar putusnya SSH tidak menutup proses; tmux tidak membuat tahap berikutnya berjalan.

**Target pekerjaan:** 15 training baru, 45 evaluasi Keras, 15 konversi, dan 45 evaluasi TFLite. Tidak ada bobot terlatih lama yang diperlukan untuk memulai training VM. Metode yang dipertahankan berasal dari penelitian terdahulu; paket VM ini memakai istilah deskriptif dan tidak membawa arsip hasil eksplorasi lokal.

### Batas pekerjaan persiapan dan pelaksanaan di VM

Paket ini menyiapkan kode, data transfer, panduan, dan bukti acceptance lokal. Akses SSH/host VM tidak diberikan kepada penyusun paket; output spesifikasi VM berasal dari pemeriksaan yang Anda kirim. Karena itu, GPU Docker, build image, resource container, rebuild penuh, dan 15 training di VM **belum boleh dianggap lulus hanya karena paket sudah diterima**. Anda menjalankan acceptance VM pada tahap 2-7 dan mencatat hasil aktualnya sebelum training penelitian. Dosen dapat melihat jejak kerja Anda langsung di VM.

## 1. Peta penelitian dan batas klaim

Alurnya adalah **raw + metadata native -> cohort -> cache fisik -> resep pelatihan final -> training dan validation -> checkpoint -> pengujian -> konversi -> pengujian TFLite -> laporan**.

| Bagian | Fungsi | Record utama |
|---|---|---:|
| PTB-XL fold 1-8 | Source training unik | 7459 |
| PTB-XL fold 9 | Validation untuk checkpoint dan early stopping | 773 |
| PTB-XL fold 10 | Pengujian internal | 778 |
| SPH | Pengujian eksternal | 14575 |
| CPSC2018 | Pengujian eksternal | 2808 |

Evaluator keluarga BBB adalah analisis sensitivitas terpisah: internal 904, SPH 15856, CPSC 2808. Denominator utama tidak diganti dengan denominator keluarga ketika hasilnya lebih baik. Tidak ada waveform, statistik, label, atau threshold target yang digunakan untuk memperbarui model selama reproduksi.

Resep pelatihan final sudah dipilih melalui eksplorasi dengan paparan hasil SPH/CPSC. Karena itu, retraining VM adalah reproduksi metode yang sudah dipilih, bukan validasi target buta. Perbandingan ini memakai tiga arsitektur spesifik dengan resep pelatihan final yang sama; bukan bukti bahwa masing-masing keluarga telah dituning sampai maksimum.

### Landasan ilmiah: apa yang berasal dari paper?

| Komponen | Landasan | Keputusan proyek yang harus dibedakan |
|---|---|---|
| Residual connection | He et al., ResNet [R1] | Implementasi ResNet18-1D, stem, pooling, dan jumlah kelas mengikuti builder yang dibekukan; paper citra tidak secara langsung mengesahkan resep pelatihan ECG. |
| Inverted residual dan linear bottleneck | Sandler et al., MobileNetV2 [R2] | Depthwise Conv1D adalah adaptasi ke sinyal1D. Tidak menggunakan bobot ImageNet. |
| Memory dan gate recurrent | Hochreiter dan Schmidhuber, LSTM [R3] | Dua layer 64 unit dan dropout0,2 adalah konfigurasi implementasi yang dipertahankan; bukan satu-satunya arsitektur LSTM yang ditentukan paper asli. |
| AdamW | Loshchilov dan Hutter [R4] | LR 3e-4, weight decay 1e-4, clip 1, batch 32, dan patience 10 merupakan konfigurasi proyek; jangan menulis semua nilainya sebagai rekomendasi paper AdamW. |
| PTB-XL dan fold | Wagner et al. dan rilis 1.0.3 [R5] | Cohort tiga kelas, Lead I, subset evaluasi, serta aturan inklusi proyek berbeda dari seluruh label PTB-XL. |
| SPH dan kode diagnosis native | Liu et al. serta rilis data/mapping resmi [R6] | SPH adalah **Shandong Provincial Hospital**. Proyek memetakan endpoint Normal/LBBB/RBBB menurut kamus yang diaudit; tidak mengubah diagnosis dari prediksi model. |
| CPSC2018 dalam rilis Challenge 2020 | Rilis dan publikasi Challenge 2020 [R7] | Dataset lokal yang dipakai, mapping SNOMED, deduplikasi, dan subset2808 record harus sesuai manifest. Tidak menyamakan seluruh cohort dengan jumlah record pada paper. |
| Resep pelatihan final dan proporsi incomplete RBBB 35% | Evaluasi konfigurasi teknis dan eksplorasi komposisi source sebelum reproduksi | Ini hasil keputusan eksploratif proyek. Tidak ada paper yang secara langsung membuktikan dosis 35% adalah optimum universal. Reproduksi tidak mencari dosis baru. |

Penjelasan dan tautan primer lengkap terdapat pada `METHODS_AND_REFERENCES.md`. Rujukan arsitektur menerangkan prinsip; manifest dan kode berversi menerangkan implementasi yang benar-benar dijalankan.

## 2. Clone, folder kerja, dan Docker

### Tujuan dan input

Anda menerima `ECG_VM_PROJECT.bundle` dan paket data ber-checksum. Bundle berisi snapshot kode, konfigurasi, dan buku ini; data dan model tidak dimasukkan ke Git. Letakkan berkas transfer pada folder `~/skripsi-ecg/transfer` di VM.

```bash
mkdir -p ~/skripsi-ecg/transfer ~/skripsi-ecg/data ~/skripsi-ecg/runs ~/skripsi-ecg/reports
cd ~/skripsi-ecg
git clone transfer/ECG_VM_PROJECT.bundle repo
cd repo
cp .env.example .env
```

Atur `.env` memakai **path absolut**, misalnya `ECG_DATA_DIR=/home/filkom/skripsi-ecg/data` dan `ECG_OUTPUT_DIR=/home/filkom/skripsi-ecg/runs`. Isikan `ECG_UID`/`ECG_GID` dari `id -u`/`id -g`; `ECG_GPU_DEVICE=0` memilih GPU yang telah diperiksa. Nilai path untuk akun Anda dapat dibaca dengan `realpath ../data` dan `realpath ../runs`. Jangan menulis `~` secara literal di `.env`. Pertahankan profil resource yang disediakan. Kode tidak bergantung drive laptop atau WSL.

| Folder host | Di container | Isi |
|---|---|---|
| `data/raw` | `/data/raw` | Waveform dan metadata raw yang diterima; baca-saja |
| `data/reference` | `/data/reference` | Manifest dan cache referensi lama; baca-saja |
| `data/processed` | `/data/processed` | Cohort/cache baru yang dibangun di VM |
| `runs` | `/outputs` | Sesi, checkpoint, log, prediksi, dan laporan |

Build image memakai builder terbatas resource:

```bash
bash tools/docker-build.sh
set -a
. ./.env.image.lock
set +a
docker compose config
docker compose run --rm cpu doctor
docker compose run --rm worker doctor --gpu
```

`doctor` memeriksa dependensi dan konfigurasi. Sebelum import/cohort/preprocessing selesai, status input belum siap adalah keadaan yang harus diselesaikan pada tahap berikutnya, bukan izin memulai training. `doctor --gpu` memeriksa akses GPU container serta lingkungan GPU. Driver host tidak dipasang ke dalam image. Jika `nvidia-smi` host bekerja tetapi GPU container tidak tersedia, ikuti bagian instalasi/pemeriksaan NVIDIA Container Toolkit pada README; jangan mengganti CUDA atau driver host secara acak.

**Lulus tahap:** image berhasil dibuat, `doctor` lulus, GPU terdeteksi, batas CPU/RAM benar, dan identitas image dicatat. Pemeriksaan GPU VM tetap harus Anda lakukan walaupun acceptance lokal paket sudah lulus.

Muat `.env.image.lock` pada setiap terminal baru sebelum memakai Compose agar identitas image yang sama digunakan. `.env.build.lock` mencatat base digest dan source manifest; jangan mengganti image di tengah resume.

Untuk memeriksa batas Docker yang benar-benar diterapkan, jalankan container uji singkat milik proyek ini:

```bash
docker compose run --rm -d --name ecg-training-limit-check --entrypoint sh cpu -c 'sleep 120'
bash tools/docker-verify-limits.sh ecg-training-limit-check
docker stop ecg-training-limit-check
```

Ini hanya pemeriksaan batas, bukan training. Container uji dihapus setelah berhenti; tidak ada perintah yang membersihkan container atau volume proyek orang lain.

### Singkatan terminal

Untuk mempersingkat perintah berikut, definisikan fungsi ini pada terminal yang sama:

```bash
ecg() { docker compose run --rm cpu "$@"; }
ecg_gpu() { docker compose run --rm worker "$@"; }
```

Contohnya `ecg status --session pelatihan_ulang_20261113` setara dengan menjalankan Docker secara lengkap. Fungsi ini hanya menjalankan satu perintah yang Anda ketik; tidak membuat antrean training. Bila membuka terminal baru, definisikan kembali fungsi tersebut.

## 3. Import data dan memeriksa asalnya

**Input:** paket data dan manifest SHA256. **Tujuan:** memastikan file yang diterima sama dengan sumber yang sudah diaudit.

Pindahkan paket dengan alat yang dapat melanjutkan transfer, seperti `rsync --partial --append-verify`. Jangan menganggap ukuran folder yang mirip sebagai bukti data identik. Dari folder repo di VM, jalankan importer host yang hanya memakai pustaka standar Python:

```bash
python3 tools/import_data.py --archive ../transfer/ECG_DATA.tar.gz --destination ../data
```

File `ECG_DATA.tar.gz.sha256` harus berada di samping arsip. Importer memverifikasi arsip/member sebelum menyatakan data siap. Bila transfer terputus, lanjutkan transfer berkas yang sama; importer tidak menganggap file parsial sebagai input sah. Sesudah import:

```bash
ecg doctor
```

Paket membawa hanya input yang diperlukan. Berkas `.part`, range unduhan, dan arsip ARR yang tidak dipakai resep pelatihan final tidak menjadi input penelitian. Pasangan raw PTB-XL resmi yang telah dipulihkan tetap disertakan dengan receipt, tanpa menyembunyikan riwayat pemulihannya. Arsip SPH dibaca secara streaming; tidak perlu mengekstrak seluruh HDF5 ke RAM atau disk.

**Periksa:** checksum, file yang hilang, versi dataset, lisensi/provenance, dan label native. Jika hash berbeda, hentikan tahap dan selesaikan transfer/integritas dahulu. Jangan mengedit manifest agar file yang berbeda tampak lolos.

Receipt import adalah `data/IMPORT_VERIFIED.json`. Pemeriksaan ulang tanpa ekstraksi tersedia melalui opsi `--verify-only` pada importer. Pembuatan paket di laptop dilakukan terpisah dengan `python tools/package_data.py --output /path/ECG_DATA.tar.gz`; perintah ini bukan tahap training dan tidak perlu diulang di VM.

## 4. Materialisasi dan audit cohort

```bash
ecg cohort
```

Perintah ini membentuk cohort kerja dari metadata dan aturan/keanggotaan frozen yang diterima. Ini bukan eksperimen untuk mengganti endpoint atau mencari subset yang skornya lebih tinggi. Ledger QC/deduplikasi historis adalah input audit yang dipertahankan; reproduksi tidak mengklaim seluruh penilaian kualitas klinis dilakukan ulang dari nol.

**Yang Anda baca:** record ID, patient ID, fold, label native, label proyek, subtype jika tersedia, alasan inklusi/eksklusi, panjang native, dan lokasi waveform efektif. Periksa bahwa pasien training, validation, dan internal test PTB-XL tidak saling tumpang tindih.

| Source training unik | Normal | LBBB | RBBB | Total |
|---|---:|---:|---:|---:|
| PTB-XL fold 1-8 | 5850 | 488 | 1121 | 7459 |

Durasi dihitung sebelum resampling. `4999/500` detik kurang dari 10 detik sehingga tidak eligible; `5000/500` detik tepat 10 detik sehingga memenuhi batas durasi. Resampling tidak boleh membuat record pendek menjadi eligible. Complete/incomplete BBB dan kode tambahan dipertahankan menurut anotasi native; subtype CPSC tetap unknown ketika sumber tidak mengatakannya.

**Lulus tahap:** seluruh ID, label, pasien, split, urutan, dan denominator sesuai referensi, tanpa konflik baru. Simpan receipt dan ringkasan cohort untuk diperlihatkan kepada dosen.

Keluaran utamanya `data/processed/COHORT.json`, `TRAINING_RECIPE.json`, `INDEX.json`, dan `COHORT_QA.json`. Tiga manifest mempertahankan urutan/keanggotaan frozen; receipt QA menjelaskan pemeriksaan terhadap raw dan native metadata.

## 5. Rebuild preprocessing fisik

```bash
ecg preprocess --rebuild
```

**Input:** cohort lulus dan raw. **Output:** cache fisik baru di VM beserta receipt perbandingan. Cache referensi bukan cache aktif untuk training VM.

Urutan yang perlu Anda pahami:

1. Baca Lead I dan metadata gain/unit; konversi ke mV sesuai format sumber.
2. Pertahankan eligibility berdasarkan durasi native.
3. Resample ke 100 Hz dengan FIR/polyphase yang sama. Rasio 500→100 adalah pecahan integer 1/5.
4. Simpan waveform fisik penuh, offset, panjang, dan identitasnya; gunakan memmap/streaming agar RAM tetap terbatas.
5. Bandingkan seluruh cache terhadap referensi, bukan hanya satu gambar. Toleransi numerik adalah `atol=rtol=1e-10`.
6. Hitung ulang statistik normalisasi source dan bobot kelas dari source training unik, sebelum augmentasi, lalu bandingkan dengan konstanta resep pelatihan final frozen.

Normalisasi memakai statistik source bukan bagian yang dipasang permanen pada raw cache. Saat training, window training mendapat augmentasi waveform terlebih dahulu lalu normalisasi statistik source; validation/testing mendapat normalisasi statistik source tanpa augmentasi. Tanpa filter tambahan berarti tidak menambahkan filter sinyal lain; FIR resampling tetap diperlukan untuk mengubah sampling rate.

Untuk record 100 Hz sepanjang 2500 sampel, window 10 detik dimulai pada 0, 1000, dan 1500. Window terakhir diselaraskan ke ujung agar tail tercakup. Probabilitas window dirata-ratakan menjadi probabilitas record; argmax diambil setelah agregasi.

**Ilustrasi:** satu source record 5000 sampel pada 500 Hz menjadi 1000 sampel pada 100 Hz. Nilai mV `x` kemudian dinormalisasi menjadi `(x - mean_source) / SD_source`. Mean dan SD bukan dihitung ulang dari setiap record target. Ilustrasi ini menerangkan alur, bukan membuktikan kesepadanan seluruh cache.

![Contoh preprocessing satu record source PTB-XL](figures/PREPROCESS_EXAMPLE.png)

Gambar memakai record source PTB-XL ID 3. Augmentasi training sengaja tidak ditampilkan agar perubahan akibat resampling dan normalisasi statistik source terlihat terpisah. Pada training sebenarnya, augmentasi waveform berlangsung sebelum normalisasi statistik source. Receipt gambar mencatat hash raw dan kesepadanan terhadap cache untuk record ini; acceptance penuh tetap mencakup semua record.

**Jika gagal:** periksa hash raw, header/gain/unit, urutan record, rasio resampling, dan versi numerik. Jangan melonggarkan toleransi atau mengganti label agar pemeriksaan lolos.

Keluaran cache aktif adalah `data/processed/physical.npy`. Baca `READY.json`, `STATISTICS_VERIFIED.json`, dan `PREPROCESS_STATE.json` pada folder yang sama. `READY` baru menjadi bukti selesai setelah rebuild dan perbandingan seluruh cache lulus.

## 6. Memahami resep pelatihan final

**Pool unik** adalah 7459 record yang tersedia. **Paparan virtual epoch** adalah 6560 window yang diberikan ke optimizer; dua angka itu tidak sama. Sampling memakai rotasi dan pembulatan deterministik dengan batas dua paparan per record per epoch.

| Komponen | Konfigurasi frozen | Makna |
|---|---|---|
| Kuota epoch | Normal 5145 / LBBB 429 / RBBB 986 | Total 6560 paparan,205 batch penuh |
| Incomplete RBBB | 35% dari paparan harapan kelas RBBB | Bukan 35% semua paparan dan bukan 35% anggota unik source |
| Complete RBBB | 65% dari paparan harapan kelas RBBB | Proporsi konteks diagnosis induk tetap dipertahankan |
| Normalisasi source | Statistik source-training unik | Mean `-0.0020394792962952933` mV, SD populasi `0.17551862287584283` mV |
| Filter | Tanpa filter tambahan | Tidak menghapus resampling |
| Augmentasi training | Jitter waktu, gain, baseline wander, noise sesuai konfigurasi frozen | Training saja, sebelum normalisasi |
| Loss | Weighted sparse categorical cross-entropy | Inverse-frequency dihitung dari kelas source unik, bukan paparan epoch |

Paparan incomplete RBBB harapan per epoch adalah 986 × 0,35 = 345,1. Jumlah aktual per epoch harus integer; rotasi mempertahankan perilaku harapan lintas epoch. Jangan menggantinya dengan sampling acak baru atau class oversampling tambahan. RNG sampling, shuffle, dan augmentasi training dipisah; nama kampanye baru tidak boleh mengubah identitas hukum sampling.

**Lulus tahap:** mean/SD, bobot kelas, class quota, max exposure, urutan source, dan hash hukum sampling cocok. Receipt paparan tiap epoch nantinya menunjukkan apa yang benar-benar dipakai training.

## 7. Memeriksa tiga model

```bash
ecg inspect-model --model resnet
ecg inspect-model --model mobilenet
ecg inspect-model --model lstm
```

Baca bentuk input `[batch,1000,1]`, output tiga probabilitas dengan urutan `Normal,LBBB,RBBB`, jumlah parameter, stem/pooling, dropout, serta struktur layer. ResNet18-1D memanfaatkan residual block; MobileNetV2-1D memanfaatkan inverted residual/depthwise; LSTM memakai dua layer 64 unit. Ketiganya bukan tiga nama untuk model yang sama.

Jumlah parameter berasal builder aktual yang dibekukan, bukan disalin dari jumlah parameter model citra. Inisialisasi memakai seed yang sama antar arsitektur, tetapi bentuk bobot berbeda sehingga bobot awal antar model tidak identik.

Setelah rebuild/cache dan manifest lulus, jalankan smoke GPU sintetis sebagai penerimaan VM:

```bash
ecg verify --session pelatihan_ulang_20261113 --inputs-only
ecg_gpu smoke-gpu
```

Smoke memakai ketiga arsitektur, batch 32 FP32, dan data sintetis; tidak menambah admission penelitian. Pastikan ini lulus sebelum memulai baris pertama dari 15 training. Jangan menjalankannya sebagai pengganti training penelitian.

Receipt smoke berada pada sesi pemeriksaan `runs/inspection/GPU_SMOKE.json`; ia terpisah dari 15 run kampanye `pelatihan_ulang_20261113`. `verify --inputs-only` memeriksa kode serta input yang siap, sedangkan `verify` tanpa opsi tersebut sebelum penelitian lengkap wajar berstatus `PENDING`.

## 8. Training manual: satu model dan satu seed

Mulai contoh pertama setelah cohort/preprocessing/doctor lulus:

```bash
ecg_gpu train --model resnet --seed 20261211 --session pelatihan_ulang_20261113
```

**Input:** cache baru VM, resep pelatihan final, seed, dan konfigurasi model. **Output:** state numerik, history epoch, validation prediction, exposure, checkpoint terpilih, dan log. Dosen dapat membaca berkas tersebut saat Anda bekerja.

| Training bersama | Nilai |
|---|---|
| Optimizer | AdamW LR 3e-4; weight decay 1e-4; beta 0,9/0,999; epsilon 1e-7 |
| Gradient clipping | Global norm 1 |
| Batch / presisi |32 / FP32; TF32 nonaktif |
| Maksimum epoch / patience |60 /10 |
| Scheduler | Tidak ada |
| Checkpoint utama | Validation macro-F1 |
| Tie | Toleransi 1e-4; CE tanpa bobot lebih rendah; kemudian epoch lebih awal sesuai implementasi frozen |

Training loss menggunakan bobot kelas. Validation CE tidak berbobot dan membantu tie checkpoint. Validation tidak melakukan update optimizer dan tidak mengonsumsi state pengacakan training secara tidak sengaja. Macro-F1 validation dihitung dari tiga kelas sehingga kegagalan kelas minoritas tidak tertutup oleh accuracy mayoritas.

History dapat berhenti sebelum 60 epoch karena patience. Epoch terakhir tidak selalu checkpoint terbaik. Jangan memilih epoch berdasarkan skor SPH/CPSC. Setelah training selesai, tahap testing tidak berjalan sendiri.

### Lima belas perintah training

Jalankan satu perintah, periksa statusnya, kemudian lanjut ke baris berikutnya ketika Anda siap. Tidak ada `for` atau perintah `run-all`.

```bash
ecg_gpu train --model resnet --seed 20261211 --session pelatihan_ulang_20261113
ecg_gpu train --model resnet --seed 20261212 --session pelatihan_ulang_20261113
ecg_gpu train --model resnet --seed 20261213 --session pelatihan_ulang_20261113
ecg_gpu train --model resnet --seed 20261214 --session pelatihan_ulang_20261113
ecg_gpu train --model resnet --seed 20261215 --session pelatihan_ulang_20261113
ecg_gpu train --model mobilenet --seed 20261211 --session pelatihan_ulang_20261113
ecg_gpu train --model mobilenet --seed 20261212 --session pelatihan_ulang_20261113
ecg_gpu train --model mobilenet --seed 20261213 --session pelatihan_ulang_20261113
ecg_gpu train --model mobilenet --seed 20261214 --session pelatihan_ulang_20261113
ecg_gpu train --model mobilenet --seed 20261215 --session pelatihan_ulang_20261113
ecg_gpu train --model lstm --seed 20261211 --session pelatihan_ulang_20261113
ecg_gpu train --model lstm --seed 20261212 --session pelatihan_ulang_20261113
ecg_gpu train --model lstm --seed 20261213 --session pelatihan_ulang_20261113
ecg_gpu train --model lstm --seed 20261214 --session pelatihan_ulang_20261113
ecg_gpu train --model lstm --seed 20261215 --session pelatihan_ulang_20261113
```

Contoh pertama yang sudah COMPLETE tidak perlu dilatih ulang ketika Anda membaca daftar ini. Menjalankan ulang identitas yang sama memverifikasi COMPLETE atau melanjutkan state; bukan admission baru. Isi `CHECKLIST_15_RUN.csv` berdasarkan bukti, bukan sekadar karena perintah pernah diketik.

Checklist pada repo adalah template. Sebelum mengisinya, salin ke folder sesi agar catatan kerja tidak mengubah kode/manifest yang sedang dibekukan:

```bash
mkdir -p ../runs/pelatihan_ulang_20261113/manual
cp docs/CHECKLIST_15_RUN.csv ../runs/pelatihan_ulang_20261113/manual/CHECKLIST_15_RUN.csv
```

Isilah salinan tersebut menggunakan editor atau spreadsheet. Catat tanggal, epoch terpilih, status setiap dataset, serta alasan pause/kegagalan pada kolom catatan. Jangan mengedit konfigurasi ilmiah pada repo di tengah resume sebuah run.

## 9. Validation, checkpoint, pause, dan resume

```bash
ecg validation --model resnet --seed 20261211 --session pelatihan_ulang_20261113
ecg status --session pelatihan_ulang_20261113
```

Cocokkan epoch terpilih, nilai F1/CE, history, hash numeric state, dan 773 ID validation. Simpan bukti bahwa checkpoint ini berasal dari training VM. Validation yang sudah committed tidak diulang hanya untuk mencari skor lain.

Untuk meminta jeda training dari terminal lain di folder repo, buat penanda berikut. Aplikasi memeriksanya pada batas aman; jangan mematikan container secara paksa.

```bash
touch ../runs/pelatihan_ulang_20261113/PAUSE_REQUEST
```

Tunggu pesan checkpoint aman dan proses keluar. Baca status serta alasan jedanya. Saat Anda siap melanjutkan, hapus hanya penanda sesi ini, kemudian periksa kesiapan resume:

```bash
rm -- ../runs/pelatihan_ulang_20261113/PAUSE_REQUEST
```

```bash
ecg status --session pelatihan_ulang_20261113
ecg_gpu resume-ready --session pelatihan_ulang_20261113
```

Untuk tahap CPU yang dijeda, gunakan `ecg resume-ready` dengan sesi yang sama; untuk training/evaluasi GPU gunakan `ecg_gpu`. Setelah pesan aman 120 detik lulus, ketik kembali perintah tahap yang sama. `resume-ready` sendiri tidak menjalankan training. Jangan memulai seed lain untuk melewati guard.

Putusnya proses karena OOM/SIGKILL tidak menjamin checkpoint baru sempat disimpan. Resume memakai checkpoint terakhir yang committed; sebagian batch setelah checkpoint itu dapat dihitung kembali. Bobot, optimizer, sampling order/cursor, RNG, history, dan selector dipulihkan bersama. Perubahan image/kode/metode tidak boleh disisipkan ke resume lama secara diam-diam.

## 10. Evaluasi checkpoint Keras

Contoh untuk checkpoint pertama:

```bash
ecg_gpu evaluate --model resnet --seed 20261211 --session pelatihan_ulang_20261113 --dataset ptbxl
ecg_gpu evaluate --model resnet --seed 20261211 --session pelatihan_ulang_20261113 --dataset sph
ecg_gpu evaluate --model resnet --seed 20261211 --session pelatihan_ulang_20261113 --dataset cpsc2018
```

Ulangi tiga perintah ini dengan identitas model/seed pada setiap baris checklist. Ini menghasilkan 45 set evaluasi Keras. Parameter lengkap untuk setiap run tersedia pada `COMMANDS_PER_RUN.md`.

Probabilitas union cohort disimpan, kemudian mask frozen memisahkan endpoint utama dan keluarga. Jangan menulis macro-F1 pada strata satu kelas sebagai pengganti recall kelas tersebut. Baca accuracy, balanced accuracy, macro/per-kelas precision-recall-F1, AUROC OvR, FPR, ECE15, confusion matrix, support, dan coverage.

Cara membaca metrik: precision kelas adalah `TP/(TP+FP)`, recall adalah `TP/(TP+FN)`, dan F1 adalah rata-rata harmonik precision/recall. Macro-F1 merata-ratakan F1 tiga kelas dengan bobot sama; accuracy adalah proporsi semua record yang benar. Balanced accuracy merata-ratakan recall kelas yang memiliki support. AUROC menilai pemeringkatan probabilitas sepanjang threshold dan tidak sama dengan F1 argmax. ECE15 membandingkan confidence dengan proporsi benar pada 15 bin; confidence tinggi sendiri bukan bukti prediksi benar.

Contoh mekanik, bukan hasil penelitian: dengan urutan `Normal,LBBB,RBBB`, probabilitas `[0.1,0.2,0.7]` menghasilkan label RBBB. Jika label native record adalah Normal, confusion matrix bertambah pada baris Normal/kolom RBBB. Untuk record multiwindow, rata-ratakan dahulu ketiga probabilitas antarwindow; jangan menghitung voting label sebagai pengganti rerata softmax.

**Lulus tahap:** jumlah ID/coverage cocok, probabilitas finite dan berjumlah satu, agregasi record benar, checkpoint hash benar, dan prediksi tersegel. Hasil yang sudah tersegel digunakan kembali; tidak perlu melakukan inferensi ulang saat menggambar grafik.

## 11. Konversi seluruh checkpoint VM ke TFLite

```bash
ecg convert --model resnet --seed 20261211 --session pelatihan_ulang_20261113
```

Jalankan untuk 15 model pada checklist. Konversi memakai checkpoint terpilih baru, mengubah input menjadi tetap`[1,1000,1]`, dan menghasilkan TFLite FP32 dengan operasi builtins. Ini bukan kuantisasi INT8, retraining, atau fitting pada target.

Konversi memeriksa 773 record validation: probabilitas dibandingkan dengan Keras, `maxabs≤0,005` dan agreement argmax≥99,5%. Catat nilai aktualnya meskipun lulus. Metadata model harus menyertakan identitas checkpoint, seed, urutan kelas, statistik normalisasi source, pipeline, dan hash TFLite. File yang sudah ada tidak ditimpa tanpa pemeriksaan identitas.

**Jika gagal:** baca pesan operasi tidak didukung, bentuk tensor, numeric parity, dan environment. Jangan mengaktifkan mixed precision atau mengganti arsitektur untuk membuat konversi lolos. Konversi tidak mengubah pilihan checkpoint utama.

## 12. Evaluasi TFLite pada tiga dataset

```bash
ecg evaluate-tflite --model resnet --seed 20261211 --session pelatihan_ulang_20261113 --dataset ptbxl
ecg evaluate-tflite --model resnet --seed 20261211 --session pelatihan_ulang_20261113 --dataset sph
ecg evaluate-tflite --model resnet --seed 20261211 --session pelatihan_ulang_20261113 --dataset cpsc2018
```

Ulangi untuk 15 model sehingga terdapat 45 set evaluasi TFLite. Gunakan window, normalisasi, urutan kelas, reset state, dan rerata softmax record yang sama dengan Keras. LSTM tidak boleh membawa state record sebelumnya ke record berikutnya.

Bandingkan prediksi/metrik Keras dan TFLite serta catat selisihnya. Perbedaan kecil numerik dapat terjadi, terutama pada probabilitas yang hampir tie. Jangan menggunakan label target untuk memilih koreksi keputusan. Latensi CPU VM tidak disamakan dengan latensi Android Samsung atau bukti deployment smartphone.

## 13. Menyusun laporan dan bukti kerja

```bash
ecg results --session pelatihan_ulang_20261113
ecg bootstrap --session pelatihan_ulang_20261113 --dataset ptbxl
ecg bootstrap --session pelatihan_ulang_20261113 --dataset sph
ecg bootstrap --session pelatihan_ulang_20261113 --dataset cpsc2018
ecg results --session pelatihan_ulang_20261113
ecg verify --session pelatihan_ulang_20261113
```

Bootstrap memakai 10000 replikasi, dua proses, satu thread numerik per proses. Klaster pasien digunakan pada PTB/SPH bila tersedia; CPSC memakai record. Draw yang sama dipakai ketika membandingkan model dalam cohort yang sama. CI sampling bukan SD training. Mean lima seed berarti rerata metrik lima model individual, bukan ensemble probabilitas.

Laporan memuat 15 run, epoch terpilih/terakhir, kondisi environment, seluruh metrik utama/kelas, mean/SD, confusion matrix, grafik, coverage, perbandingan Keras-TFLite, dan batas interpretasi. Laporan VM memakai hasil baru yang Anda jalankan. Bila hasil lama dibahas terpisah di skripsi, perbandingannya bersifat deskriptif karena GPU/runtime eksekusi berbeda. Reproduksi yang sah tidak mensyaratkan angka identik atau lebih tinggi daripada hasil lama.

`results` dapat dipanggil lagi untuk menyusun ulang tampilan dari artefak yang sudah ada; tidak melakukan training atau inferensi ulang. Ketika penelitian belum lengkap, baca jumlah run/seed yang tersedia dan status parsialnya. Jangan menulis mean lima seed jika baru tiga seed selesai. Verifikasi akhir baru dinyatakan lengkap ketika15 training,45 evaluasi Keras,15 konversi,45 evaluasi TFLite, dan bootstrap yang didaftarkan tersedia serta valid.

Setelah selesai, berikan dosen lokasi kode/commit, image/digest, data manifest, protokol VM, log, checkpoint, prediksi, laporan, dan receipt verifikasi. Tidak diperlukan server dashboard. Dosen dapat memeriksa folder kerja dan log langsung di VM.

## 14. Resource dan pemulihan yang perlu dipahami

| Pengamanan | Nilai awal |
|---|---|
| Proses berat proyek | Satu |
| CPU / RAM container |4 CPU /8 GiB |
| Swap container | Tidak memakai swap |
| TensorFlow allocator GPU |6144 MiB |
| Cadangan RAM host | Minimal 20% total RAM |
| Cadangan disk | Minimal 20% filesystem atau 20 GiB, yang lebih besar |
| GPU global | Ambang pantau 80% VRAM total |
| Suhu |80°C selama 30 detik: pause;85°C: penghentian aman |
| Resume | Manual, suhu ≤78°C dan aman 120 detik |
| Telemetry / checkpoint berkala |5 detik /maksimum120 detik pada batas batch |

RAM available lebih berguna daripada free karena Linux memakai RAM untuk cache yang dapat direklamasi. Swap host yang sudah terpakai tidak berarti container ini harus mengubah pengaturan swap global. Batas allocator TensorFlow tidak mencakup seluruh driver/context; telemetry GPU total tetap diperlukan.

GPU-util 100% sesaat berarti GPU sedang sibuk, berbeda dari memori penuh. Jangan menjalankan `nvidia-smi` untuk mengubah power limit, menghentikan proses teman, atau melakukan `docker system prune` global. Lock proyek mencegah dua pekerjaan Anda berjalan bersamaan; lock ini tidak mengendalikan pekerjaan pengguna lain.

| Gejala | Pemeriksaan dan tindakan |
|---|---|
| GPU host ada, GPU container tidak ada | Periksa NVIDIA Container Toolkit/runtime dan `doctor --gpu`; jangan menjalankan penelitian melalui CPU fallback. |
| Hash mismatch | Periksa paket, transfer, versi dan file efektif; hentikan sampai integritas jelas. |
| Cohort count berbeda | Periksa manifest, aturan native, deduplikasi dan split; tidak menghapus record untuk mengejar angka/skor. |
| Pause karena resource | Baca status/telemetry, tunggu atau bebaskan hanya pekerjaan sendiri, lalu resume identitas sama. |
| Container exit 137/OOM | Periksa memory events/log dan checkpoint committed; jangan mengklaim checkpoint saat OOM tersimpan. |
| Already COMPLETE | Verifikasi dan lanjut ke tahap berikutnya; tidak melatih ulang run tersebut. |
| Hasil salah satu seed buruk | Tetap laporkan. Tidak mengganti seed atau membuangnya berdasarkan skor target. |
| Source validation baik, target buruk | Ini dapat menunjukkan domain shift; bukan alasan langsung mengubah preprocessing target. |

## 15. Tanya jawab singkat untuk diskusi dengan dosen

**Mengapa Docker?** Agar versi library serta cara menjalankan kode terkendali dan terpisah dari instalasi bersama. Dataset/output tetap terlihat pada folder host. Docker sendiri tidak menjamin eksperimen benar; cohort, numerik, resource, dan provenance tetap diuji.

**Apa yang benar-benar dilakukan ulang?** Semua 15 model dilatih ulang dari inisialisasi acak di VM. Cohort frozen dimaterialisasi/diaudit dan preprocessing waveform dibangun ulang dari raw. Kamus, ledger QC/deduplikasi, dan aturan eksperimen lama digunakan kembali sebagai referensi yang transparan.

**Mengapa tidak memakai model seed terbaik saja?** Lima seed menunjukkan variasi akibat inisialisasi/sampling. Semua seed yang ditetapkan dilaporkan agar pilihan tidak bergantung pada hasil target yang menyenangkan.

**Mengapa target tidak dipakai untuk checkpoint?** Agar satu lintasan training hanya mengikuti validation source. Testing mengukur hasil checkpoint yang sudah dipilih, bukan membantu memilih epoch lagi.

**Mengapa validation otomatis jika proses saya manual?** Perpindahan tahap dilakukan Anda. Validation per epoch adalah bagian algoritme training untuk menghitung checkpoint dan patience dengan aturan yang tetap.

**Apakah tiga model pasti adil?** Data, recipe, seed roster, loss, dan kebijakan training disamakan. Namun resep pelatihan final dikembangkan terutama melalui ResNet, dan kapasitas/inductive bias tiap arsitektur berbeda. Ini perbandingan tiga implementasi di bawah resep bersama, bukan klaim batas terbaik tiap keluarga.

**Apakah 35% incomplete RBBB berdasarkan paper?** Tidak sebagai dosis optimum universal. Dosis itu berasal dari eksplorasi proyek sebelumnya dan kini dikunci untuk reproduksi. Paper mendukung konsep/model/dataset; hasil eksperimen mendukung alasan memilih resep ini dalam konteks proyek.

**Mengapa skor VM mungkin tidak identik?** Operasi deterministik pada environment yang sama tidak menjamin hasil bitwise identik pada perangkat keras lain. Catat image, driver, GPU, seed, metode, serta perubahan numeriknya. Jangan mengubah seed atau threshold supaya cocok.

**Apakah hasil ini membuktikan kelayakan klinis?** Tidak. Target pernah digunakan adaptif, data merupakan subset penelitian, dan tidak ada studi klinis prospektif pada pasien baru.

## Referensi primer

[R1] He et al. *Deep Residual Learning for Image Recognition*. https://arxiv.org/abs/1512.03385  
[R2] Sandler et al. *MobileNetV2: Inverted Residuals and Linear Bottlenecks*. https://arxiv.org/abs/1801.04381  
[R3] Hochreiter dan Schmidhuber. *Long Short-Term Memory*. Neural Computation 9(8),1735-1780(1997). https://doi.org/10.1162/neco.1997.9.8.1735  
[R4] Loshchilov dan Hutter. *Decoupled Weight Decay Regularization*. https://arxiv.org/abs/1711.05101  
[R5] Wagner et al. *PTB-XL, a large publicly available electrocardiography dataset*. https://doi.org/10.1038/s41597-020-0495-6 ; rilis 1.0.3: https://physionet.org/content/ptb-xl/1.0.3/  
[R6] Liu et al. *A large-scale multi-label 12-lead electrocardiogram database with standardized diagnostic statements*. https://doi.org/10.1038/s41597-022-01403-5 ; data SPH v1: https://doi.org/10.6084/m9.figshare.17912444.v1 ; mapping: https://doi.org/10.6084/m9.figshare.19738468.v1  
[R7] Perez Alday et al. *Classification of12-lead ECGs: the PhysioNet/Computing in Cardiology Challenge 2020*. https://doi.org/10.1088/1361-6579/abc960 ; rilisdata: https://physionet.org/content/challenge-2020/1.0.2/  
[R8] TensorFlow. GPU memory control: https://www.tensorflow.org/guide/gpu ; tested GPU build configuration: https://www.tensorflow.org/install/source#gpu  
[R9] Docker. Resource constraints: https://docs.docker.com/engine/containers/resource_constraints/ ; bounded builder: https://docs.docker.com/build/builders/drivers/docker-container/
