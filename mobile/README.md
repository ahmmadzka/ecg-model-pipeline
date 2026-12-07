# mobile-V2210

Aplikasi evaluasi ECG Android, paket **id.ac.ecg.mobileedge**, label **ECG Mobile
Edge**, versi **0.18 / versionCode 17**. Nama pengembangan mobile-V2210
berada dalam dokumentasi, bukan label aplikasi.

Versi 0.17 memperjelas nama dan asal paket, status, satuan pengukuran dan tampilan
komparasi Batch untuk dokumentasi Bab V. ID paket, UUID hasil, format ekspor,
dan profil Stream tetap dipakai untuk penelusuran dan kompatibilitas.

## Pemakaian

1. Kelola ZIP model dan dataset melalui menu Model/Dataset. Paket fixed-lengthv1
   dan full-record variable-lengthv2 tetap didukung; tidak menerima CSV sinyal mentah.
2. Evaluasi → Batch → pilih model/dataset/backend/thread → Mulai Evaluasi.
   Persiapan berada di satu halaman tanpa tombol Lanjut.
3. Layar proses menampilkan ECG, progres, accuracy/macroF1 sementara, benar/salah,
   serta CPU/PSS RAM. Prediksi berlaku per rekaman, bukan per detak.
4. Pindah menu mempertahankan sesi; kembali ke Evaluasi membuka sesi aktif. Rotasi
   mempertahankan state. Masuk latar belakang atau mengunci HP menghentikan sesi
   sebagai tidak lengkap; tidak ada foreground service atau auto-resume.
5. Setelah selesai pilih **Simpan Hasil**, isi nama opsional (kosong → H01, H02, dst.), atau **Buang Hasil** sebelum sesi baru.
   Hasil sementara belum masuk riwayat dan tidak dipulihkan setelah proses dimatikan.
6. Hasil menyediakan tabel terbaru, detail klasifikasi/performa, pencarian prediksi,
   confusion matrix, komparasi2–3 hasil kompatibel, ekspor JSON/CSV/arsip ZIP.
   Simpan berbeda dari ekspor; hasil lama tetap terbaca.
7. Grafik Batch membaca dataset dengan hash cocok tanpa inferensi ulang. Tanpa
   dataset, hasil numerik tetap tersedia dan grafik menjelaskan sumber tidak tersedia.

## Stream Polar H10

Pengguna meminta aktivasi penuh pada24Oktober2026. Penguncian versi lama diganti
integrasi sensor. Pilih model, buka Pairing, pilih kondisi sesi dan hubungkan sensor.
Dialog pairing memiliki latar blur; izin Bluetooth diperlukan, dan izin lokasi
untuk BLE pada Android sebelum12.

Profil awal tiga model seed42 tetap dipertahankan. Versi12 juga menerima tiga
model E35 seed20261215 (ResNet18-1D, MobileNetV2-1D, LSTM2×64) dengan hash model,
pipeline, statistik, urutan kelas, dan bentuk tensor yang cocok. E35 memakai
mean source −0,0020394792962952933mV dan SD populasi0,17551862287584283mV;
hasilnya diberi profil `h10_130_100_e35_source_stats_v1` dan protokol
`stream_session_e35_v1`. Statistik seed42 tidak diubah. Model lain tetap dapat
dipakai pada Batch. ECG130Hz sensor → jendela10detik →
resample100Hz → normalisasi statistik source-training yang dibekukan. Tidak memakai
filter/z-score pipeline eksperimen lama250Hz. Bersiap20–30detik (termasuk kesiapan model/sinyal), aktif300detik,
prediksi setiap2detik, satu interpreter,50warm-up sebelum membuka stream sensor.

Versi 0.18 menambahkan empat paket fixed-length FP32 seed 20261211 untuk
pengukuran E-04: ResNet18-1D, MobileNetV2-1D α0,35, LSTM 2×256, dan GRU 2×208.
Profil `h10_130_100_e04_source_stats_v1` memakai statistik source-training yang
dibekukan. Lima puluh pemanasan selesai sebelum persiapan sinyal 20–30 detik.
Log `stream_session_e04_v1` menyimpan durasi pemanasan, persiapan sinyal, dan waktu
aktif secara terpisah. Alur Batch dan profil Stream sebelumnya tetap tersedia.

Tanpa ground truth, Stream tidak menghitung accuracy/P/R/F1/confusion matrix. BPM
hanya dari layanan HR Polar bila tersedia; jendela bukan jumlah detak. ECG dada H10
berbeda dari LeadI training; confidence bukan validasi diagnosis atau akurasi live.
Gap mengosongkan buffer; disconnect menghentikan sesi tanpa resume otomatis.
**Status terbaru sensor fisik: V6_STANDBY_TEST_REPORT.md dan laporan P01 di physical-tests/20261027.** Fixture/build tidak
membuktikan keberhasilan pairing dan kualitas sinyal sensor nyata.

## Pengukuran dan kompatibilitas

Protokol aktif `batch_session_ui_v5` dan `stream_session_ui_v6`. Grafik dan telemetri
menambah overhead sesi. Benchmark lama `record_cost_v2_no_wave_animation` tidak
digabungkan dengan hasil UI. CPU utama=% kapasitas CPU perangkat; nilai satu-inti
juga disimpan. RAM=PSS MiB, sampling sekitar1Hz. Latensi wall, invoke-only, throughput
inferensi dan laju aktual sesi dibedakan.50warm-up tidak termasuk prediksi/durasi aktif.
Tidak ada training, konversi, crop/padding atau perubahan preprocessing Batch.

## Build dan bukti

Gunakan JDK21 dan Gradle8.13 lokal dalam Mobile/tools. Jalankan task assembleRelease,
assembleReleaseAndroidTest, testDebugUnitTest dan lintRelease dengan modeATestBuildType
release serta cache Mobile/tools/gradle-home. Sertifikat pembaruan sama; pasang dengan
install -r, **jangan uninstall/clear data**. APK tes terpisah dari APK produksi.

Gunakan selector instrumentation yang sesuai. Snapshot preservasi hanya dibuat
sebelum pembaruan sekali jalan; campaign UI lama adalah bukti historis.

- IMPLEMENTATION_GUIDE.md: pemetaan kode dan diagram untuk Bab5.2–5.3.
- V4_TEST_REPORT.md: cakupan pengujian aktual versi4.
- TEST_REPORT.md: bukti historis versi2/3 dan rujukan versi4.
- dist/: APK dan receipt penyerahan terverifikasi.

Basis historis adalah hotfixv2; versi3 menambah full-record100Hz. Hasil penelitian
versi3 pada Model/experiments/ptbxl_cpsc_repeats_mobile_20261024/mobile dipertahankan;
hasil tersebut bukan otomatis bukti regresi versi4.

## Penyempurnaan tampilan versi 5

- Model, Dataset dan Hasil memakai orange; Batch hijau neon; Stream kuning; tombol dialog putih dengan sudut membulat dan snapshot blur.
- Persiapan Batch/Stream menggunakan layout serta komponen konfigurasi yang sama. Stream mengganti sumber dataset dengan Pairing Polar H10. Kondisi sesi dan detail protokol berada di panel pairing.
- Layar proses memakai kartu angka, grafik dan label aktual/prediksi per rekaman. Kontrol grafik hanya sebelumnya/berikutnya. Tidak melakukan klasifikasi per detak atau menambahkan deteksi R-peak.
- Nama hasil disimpan pada `display_name`; UUID, konfigurasi, data pengukuran dan ekspor tetap tersedia. Hasil lama tanpa nama memiliki judul tanggal sebagai fallback.
- Pemilihan komparasi menampilkan nama/model/sumber/waktu; komparasi menyusun 2–3 kolom dalam lebar layar, terpisah Klasifikasi dan Performa. Hash tetap digunakan untuk validasi internal, bukan ditampilkan sebagai isi tabel.
- Detail hasil memakai tabel lebar layar dan bagian Detail performa yang bisa dibuka. Angka pengukuran tetap disimpan lengkap.
- Kesiapan Polar memeriksa apakah ECG 130 Hz tersedia, dengan timeout dan tombol Periksa sensor. Kondisi scan, izin, baterai dan koneksi tetap berasal dari SDK. Build dan fixture tidak membuktikan sesi sensor fisik.

Lihat `V5_UI_TEST_REPORT.md` untuk cakupan verifikasi kandidat penyerahan. Protokol UI v5 tidak dipasangkan dengan hasil protokol v4 dalam komparasi.


## Pembaruan 27 Oktober 2026 — persiapan Stream dan tombol

Kondisi sesi dipilih dari Duduk, Berdiri, Berbaring terlentang, Berbaring
menyamping, Berbaring tengkurap, dan Berolahraga melalui panel Polar H10.
Setelah Mulai Evaluasi, popup blur menampilkan instruksi kondisi dan hitung mundur.
Persiapan paling cepat 20 detik, menunggu model/50 warm-up dan 10 detik ECG kontinu;
jika belum siap hingga 30 detik sesi dihentikan untuk dicoba ulang. Rotasi tidak
mengulang hitung mundur. Batalkan sesi tersedia di popup.

Sebelum aktif, sinyal hanya mengisi buffer terbatas. Pada titik mulai aktif,
1300 sampel konteks jendela pertama disimpan terpisah dalam `context_ecg.csv`.
`raw_ecg.csv`, jumlah sampel aktif, durasi, prediksi, dan CPU/PSS hanya mencakup
fase aktif. Konteks tetap diperlukan untuk merekonstruksi prediksi pertama;
bukan tambahan durasi pengamatan. Protokol baru `stream_session_ui_v6` tidak
digabungkan dengan hasil Stream v5. Preprocessing dan model tetap sama.

Tombol umum putih, teks navy tebal, tinggi 48dp. Tombol masuk mode dan pilihan
backend/thread tetap hijau Batch atau kuning Stream. Latar navigasi bawah navy,
ikon/teks diperjelas. Panel Polar memakai konten bergulir dengan footer tetap.
Ringkasan CPU Stream kini membaca `process_cpu_percent` yang benar; arsip lama
seperti P01 tidak ditulis ulang. Ambang kesegaran paket 1200ms mengikuti temuan
pengiriman paket sensor fisik, tanpa melonggarkan pemeriksaan timestamp sampel.

Lihat `V6_STANDBY_TEST_REPORT.md` untuk cakupan aktual pengujian.


## Perapian kontrol v7 — 27 Oktober 2026

- Tombol popup putih dengan ruang internal panel 24dp kiri/kanan, 12dp atas,
  20dp bawah; berlaku untuk konfirmasi, simpan nama, pemilih, dan panel Polar.
- Mulai Evaluasi kembali mengikuti hijau Batch atau kuning Stream.
- Spesifikasi perangkat memakai navy utama, teks putih dan garis putih 1dp.
- CPU/NNAPI/thread: tanpa centang; aktif terisi warna mode dengan teks navy,
  tidak aktif navy dengan teks/garis warna mode. Tinggi 48dp, lebar CPU/NNAPI
  sama (minimum96dp), seluruh thread sama (minimum56dp); lebar tidak berubah
  saat checked. Lebar minimum menyesuaikan pengukuran teks pada skala font.
- Jalur sesi, format hasil, model, dan preprocessing tetap seperti v6.

APK: `dist/control-polish-20261027/ECG-Mobile-Edge-release.apk`.
Laporan verifikasi: `V7_CONTROL_TEST_REPORT.md`. Pemasangan dan pemeriksaan layar
HP ditunda mengikuti permintaan pengguna sebelumnya; tidak ada uji sensor baru.


## Permukaan, jarak dan hierarki v8 — 27 Oktober 2026

Spesifikasi dan pilihan CPU/NNAPI/thread yang tidak aktif memakai permukaan kartu
`#101B2D`; teks/garis pilihan tetap warna mode. Pairing Polar pada konfigurasi
Stream berwarna kuning. Pilihan aktif tetap hijau/kuning tanpa centang.
Kontrol memakai teks14sp terpusat; bidang visual40dp dengan area sentuh48dp,
backend minimum80dp dan thread48dp. Ukuran tetap saat status checked berubah.

Judul kartu bersama20sp tebal, subjudul16sp, isi14sp. Angka metrik utama tetap
dibedakan sebagai data. Label ke input/kontrol dan pairing ke status diberi
jarak8dp. Popup memakai tepi konten24dp yang sama; margin kanan bawaan tombol
aksi dihapus. Panel Polar membungkus konten secara dinamis dengan batas tinggi,
sehingga perubahan daftar sensor tidak meninggalkan tinggi kosong yang tetap.

Artefak v8: `dist/surface-spacing-20261027`. Lihat `V8_UI_TEST_REPORT.md`
untuk status pemasangan dan bukti pemeriksaan, bukan screenshot referensi v7.

## Evaluasi target D2.3 pada perangkat (5 November 2026)

Profil opt-in `d23_window1000_mean_softmax_v1` pada metadata kedua paket
mengaktifkan input N1 source-E35 100 Hz, window 1000/stride1000 dengan tail
end-aligned, reset state setiap window dan rerata probabilitas per record.
Paket historis tetap melalui kontrak aslinya. Profil baru menolak metadata yang
berbeda kelas, hash statistik/pipeline, bentuk, atau dtype FP32.

Kampanye: `Model/experiments/d23_phone_targets_20261105`; CPU4 dataset penuh
dilaporkan terpisah dari profil CPU1/2/4 tanpa animasi. Waktu resampling dan N1
offline tidak dihitung sebagai preprocessing HP. Versi ini memperbarui aplikasi
bersertifikat sama tanpa uninstall/clear data. Polar dan training tidak diubah.


## Riwayat dimuat sesuai kebutuhan — v10, 9 November 2026

Menu Hasil dan pemilih Komparasi hanya memuat `RunSummary` (nama, waktu, model,
sumber, mode/status, accuracy ringkas). RecyclerView membuat baris yang terlihat
saja. Tidak memuat daftar prediksi, waveform, telemetri atau metadata model lengkap
untuk menyusun daftar. Startup juga tidak lagi membuka hasil terakhir otomatis.

Untuk hasil lama, pembacaan streaming melewati isi besar dan membuat indeks kecil
sekali di `cache/result_headers_v1`. Pembukaan berikutnya memakai indeks tersebut;
cache diperbarui bila panjang/waktu perubahan berkas sumber berubah. Cache hilang
atau rusak dibangun kembali tanpa mengubah hasil asli. Hasil baru langsung diberi
ringkasan saat Simpan Hasil. Penentuan nama Hxx tidak membaca semua payload lagi.

Detail lengkap dibaca di luar UI thread saat pengguna membuka satu hasil.
Status memuat/gagal mencegah detail sebelumnya ditampilkan. Kembali ke Hasil atau
Komparasi melepaskan referensi detail dan daftar prediksi lama. Tombol Bandingkan
hanya membaca proyeksi metrik/identitas dari 2–3 UUID terpilih; prediksi dan grafik
seluruh sesi tidak ikut dimuat. Validasi kompatibilitas tetap berlaku.

APK dan bukti: `dist/lazy-results-20261109`, `V10_LAZY_RESULTS_TEST_REPORT.md`,
`verification/lazy-results-20261109`. Pembaruan sudah dipasang tanpa menghapus data.


## Perbaikan konfigurasi Batch v11 — 9 November 2026

Untuk model E35/D23, Batch mendukung CPU dengan1/2/4thread. Pilihan UI kini
mengikuti kontrak evaluator:8thread tidak ditawarkan dan NNAPI dinonaktifkan.
Pengaturan dari mode/model lain disesuaikan sebelum memulai. Kebijakan bersama
BatchExecutionPolicy juga divalidasi ViewModel dan evaluator agar kesalahan
konfigurasi tidak lagi menjadi popup `Failed requirement.`.

APKterbaru dist/batch-config-20261109; pengujianHP3arsitektur×200rekaman CPU4,
prediksi/probabilitas sama referensi, rotasi/navigasi lulus. Semua110file katalog
pasca pembersihan terjaga (15model/5dataset/30hasil). Lihat
V11_BATCH_CONFIG_TEST_REPORT.md untuk bukti dan batas pengujian. DukunganStreamE35
masih memerlukan profil sesuai model; pembaruan ini memperbaiki Batch.
