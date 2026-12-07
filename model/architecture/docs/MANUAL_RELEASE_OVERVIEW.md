# Reproduksi manual model ECG di VM

Lingkungan resmi: Docker Compose pada Linux amd64. Anda menjalankan setiap tahap
sendiri; tidak ada `run-all`, scheduler penelitian, atau perpindahan tahap otomatis.

Mulai dari [buku panduan](docs/MANUAL_BOOK_VM.md), versi PDF di
`docs/MANUAL_BOOK_VM.pdf`, [perintah tiap run](docs/COMMANDS_PER_RUN.md), dan
[checklist15 run](docs/CHECKLIST_15_RUN.csv). [Metode dan referensi](docs/METHODS_AND_REFERENCES.md)
memisahkan dasar paper dari keputusan eksploratif resep pelatihan final.

## Keluaran penelitian yang Anda jalankan di VM

* 3 arsitektur x 5 seed20261211-20261215 =15 training baru dari inisialisasi acak.
* 45 evaluasi Keras,15 konversi FP32 TFLite,45 evaluasi TFLite.
* Raw dan cohort tetap; cache dibangun ulang di VM dan dicocokkan dengan referensi.
* Satu proses berat; CPU4, RAM8 GiB tanpa swap container, allocator GPU 6144 MiB.
* Validation 773 menentukan checkpoint; PTB-XL 778 internal, SPH 14575 dan CPSC 2808 eksternal.

## Mulai manual

Di VM, letakkan bundle kode dan paket data berikut sidecar SHA256 pada folder
`~/skripsi-ecg/transfer`. Bundle kode tidak berisi data atau bobot terlatih.

```bash
mkdir -p ~/skripsi-ecg/{transfer,data,runs,reports}
cd ~/skripsi-ecg
git clone transfer/ECG_VM_PROJECT.bundle repo
cd repo
cp .env.example .env
```

Isi `.env` dengan path absolut data/runs serta UID/GID milik Anda. Kemudian ikuti
langkah build dan import di buku. Contoh setelah image dan data siap:

```bash
set -a; . ./.env.image.lock; set +a
docker compose run --rm cpu cohort
docker compose run --rm cpu preprocess --rebuild
docker compose run --rm cpu verify --inputs-only
docker compose run --rm worker smoke-gpu
docker compose run --rm worker train --model resnet --seed 20261211 --session pelatihan_ulang_20261113
docker compose run --rm cpu validation --model resnet --seed 20261211 --session pelatihan_ulang_20261113
docker compose run --rm worker evaluate --model resnet --seed 20261211 --session pelatihan_ulang_20261113 --dataset ptbxl
```

Setiap perintah selesai pada tahap tersebut. Hasil/log berada pada bind mount host,
bukan lapisan sementara container. `status` tersedia sebelum training; `verify`
akhir berstatusPENDING sampai artefak dan bootstrap lengkap.

## Paket dan kompatibilitas

### Pemeriksaan NVIDIA Container Toolkit (sekali di VM)

Docker/Compose sudah tersedia menurut inventaris VM. Periksa toolkit dan GPU
container sebelum penelitian:

```bash
nvidia-smi
nvidia-ctk --version
docker compose run --rm worker doctor --gpu
```

Jika `docker info` ditolak karena izin socket, akun pelaksana perlu akses Docker
sebelum mengikuti perintah buku. Dengan izin sudo yang sudah tersedia:

```bash
sudo usermod -aG docker "$(id -un)"
```

Keluar lalu login ulang ke VM; periksa `docker info`, kembali ke folder repo,
dan muat kembali `.env.image.lock`. Perubahan grup hanya untuk akun pelaksana;
tidak perlu mengganti izin socket Docker menjadi dapat ditulis semua orang.

Jika toolkit belum tersedia, berikut langkah dari [panduan resmi NVIDIA](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html).
Ini konfigurasi host sekali saja, dijalankan manual. Konfigurasi/restart Docker
dikerjakan pada waktu yang disepakati ketika tidak ada pekerjaan teman berjalan;
jika akses GPU container sudah bekerja, langkah pemasangan ini dilewati.

```bash
sudo apt-get update
sudo apt-get install -y --no-install-recommends ca-certificates curl gnupg2
curl -fsSL https://nvidia.github.io/libnvidia-container/gpgkey | sudo gpg --dearmor -o /usr/share/keyrings/nvidia-container-toolkit-keyring.gpg
curl -fsSL https://nvidia.github.io/libnvidia-container/stable/deb/nvidia-container-toolkit.list | sed 's#deb https://#deb [signed-by=/usr/share/keyrings/nvidia-container-toolkit-keyring.gpg] https://#g' | sudo tee /etc/apt/sources.list.d/nvidia-container-toolkit.list
sudo apt-get update
sudo apt-get install -y nvidia-container-toolkit
sudo nvidia-ctk runtime configure --runtime=docker
sudo systemctl restart docker
nvidia-ctk --version
docker compose run --rm worker doctor --gpu
```

Catat versi toolkit pada log persiapan. Langkah ini tidak memasang/mengganti
driver GPU atau CUDA sistem. Jika masih gagal, hentikan tahap GPU dan simpan
log; jangan meneruskan training sebagai CPU fallback.

`tools/package_data.py` dijalankan di laptop sumber untuk membuat data transfer;
`tools/import_data.py` dijalankan manual di VM. Keduanya memverifikasi checksum.
`SOURCE_MANIFEST.json` mengunci kode release; `configs/VM_REPRODUCTION_V1.json`
mendefinisikan15 training baru. Nama konfigurasi pada paket VM menjelaskan fungsinya.
Resep, anggota data, dan pengaturan numerik tetap sama; perubahan penamaan tidak mengubah metode penelitian.

Image baru memperoleh identitas immutable setelah Anda menjalankan build yang
lulus di VM. Hasil pengujian lokal dan bagian acceptance VM yang masih harus
dijalankan tercatat pada paket release; jangan menganggap adanya Dockerfile
sebagai bukti build/GPU VM sudah diuji.

Tidak memindahkan virtualenv WSL/Windows, memakai bobot penelitian lama untuk
training, mengubah batch/presisi demi melewati guard, atau menimpa hasil lama.
Angka akhir dapat berbeda antar-GPU; hasil semua seed tetap dilaporkan. Target
SPH/CPSC sudah terpapar secara adaptif dan bukan validasi target buta/klinis.
