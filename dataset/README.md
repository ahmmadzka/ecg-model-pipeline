# Dataset

Metadata kedua dataset disertakan dalam repository tanpa perubahan. File sinyal mentah tidak disertakan karena ukurannya melebihi batas GitHub, sehingga perlu diunduh dari sumber resmi dan ditempatkan sesuai struktur berikut.

```
dataset/
├── ptbxl/
│   ├── ptbxl_database.csv    disertakan
│   ├── scp_statements.csv    disertakan
│   ├── LICENSE.txt           disertakan
│   └── records500/           diunduh (21.799 rekaman, sekitar 2,6 GB)
└── sph/
    ├── metadata.csv          disertakan
    ├── code.csv              disertakan
    └── records.tar.gz        diunduh (2,28 GB, tidak perlu diekstrak)
```

## Sumber dan lisensi

| Dataset | File | Sumber | Lisensi |
|---|---|---|---|
| PTB-XL 1.0.3 | Seluruh file `ptbxl/` | <https://physionet.org/content/ptb-xl/1.0.3/> | CC BY 4.0 |
| SPH | `records.tar.gz` | <https://doi.org/10.6084/m9.figshare.17912444.v1> | CC0 |
| SPH | `metadata.csv` | <https://doi.org/10.6084/m9.figshare.17912441.v1> | CC0 |
| SPH | `code.csv` | <https://doi.org/10.6084/m9.figshare.17912507.v1> | CC0 |

PTB-XL disusun oleh Wagner, P., Strodthoff, N., Bousseljot, R., Samek, W., dan Schaeffter, T. dan dipublikasikan melalui PhysioNet (<https://doi.org/10.13026/kfzx-aw45>).

## Pengunduhan

Perintah berikut dijalankan dari root repository.

```powershell
curl.exe -L -o dataset/sph/records.tar.gz https://ndownloader.figshare.com/files/32630684
```

Folder `records500/` tersedia pada halaman PTB-XL di PhysioNet melalui unduhan ZIP atau perintah `wget` yang tercantum pada halaman tersebut.

## Checksum

| File | Algoritma | Nilai |
|---|---|---|
| `sph/records.tar.gz` | MD5 | `0beef976f54cf0a95fac9f45bb157950` |
| `sph/metadata.csv` | MD5 | `8ef8e8789059a585c89c5302c7891909` |
| `sph/code.csv` | MD5 | `9fafec6cc6e1ef8117e2964116654d05` |
| `ptbxl/ptbxl_database.csv` | SHA-256 | `7600de9c1b27d181d850b3c6038a35d7c3ddb6bb33b702e3a20252a6859d216b` |

Checksum file PTB-XL lainnya tersedia pada `SHA256SUMS.txt` di halaman PhysioNet.
