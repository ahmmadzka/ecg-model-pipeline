# Klasifikasi ECG Satu Lead: Normal, LBBB, dan RBBB

Repository ini memuat source code pembentukan kohort, preprocessing, training, validation, evaluasi, dan konversi model pada penelitian skripsi. Model mengklasifikasikan sinyal ECG Lead I ke dalam tiga kelas, yaitu Normal, left bundle branch block (LBBB), dan right bundle branch block (RBBB). Source code aplikasi Android tersedia pada repository terpisah.

Model dan source code ini ditujukan untuk penelitian, bukan untuk diagnosis klinis.

## Struktur repository

```
├── dataset/                metadata PTB-XL dan SPH, serta petunjuk pengunduhan sinyal
├── notebook_utama/          notebook penelitian (01–08)
├── src/
│   ├── ecg_utils.py         konfigurasi, input/output file, akses data dan model
│   ├── ecg_preprocessing.py resampling, windowing, standardization, augmentation
│   ├── ecg_models.py        arsitektur ResNet18-1D, MobileNetV2-1D, LSTM, GRU
│   ├── ecg_training.py      sampling, pemilihan checkpoint, training loop
│   └── ecg_evaluation.py    metrik dan inference pada tingkat rekaman
├── reference/               statistik acuan, serta sampling recipe model penelitian (7.459)
├── config.example.json      template konfigurasi path
└── requirements.txt
```

## Notebook

| No. | Notebook | Isi | Output |
|---|---|---|---|
| 01 | `01_ptbxl_cohort` | Seleksi rekaman PTB-XL | `ptbxl_cohort.csv` |
| 02 | `02_sph_cohort` | Seleksi rekaman, pemeriksaan kualitas, dan penghapusan duplikat SPH | `sph_cohort_500hz.csv` |
| 03 | `03_preprocessing` | Resampling, windowing, statistik data latih, augmentation, standardization | `*_signals_100hz.npy`, `training_statistics_6560.json` |
| 04 | `04_model_architecture` | Definisi dan jumlah parameter empat arsitektur | |
| 05 | `05_training_validation` | Sampling, training, pemilihan checkpoint, early stopping | `model.keras` |
| 06 | `06_evaluation` | Evaluasi pada data uji internal dan eksternal | `metrics.csv` |
| 07 | `07_tflite_conversion` | Konversi ke TensorFlow Lite dan parity test | `model.tflite` |
| 08 | `08_research_results` | Rekapitulasi 20 model penelitian | |

Seluruh output disimpan pada folder `outputs/` dan tidak disertakan dalam repository.

## Dataset

| Data | Sumber | Rekaman | Normal | LBBB | RBBB |
|---|---|---|---|---|---|
| Training | PTB-XL fold 1–8 | 6.560 | 5.701 | 428 | 431 |
| Validation | PTB-XL fold 9 | 773 | 665 | 54 | 54 |
| Uji internal | PTB-XL fold 10 | 778 | 670 | 54 | 54 |
| Uji eksternal | SPH | 14.575 | 13.793 | 83 | 699 |

Setiap epoch menggunakan seluruh 6.560 rekaman training tepat satu kali (205 batch). Statistik data training adalah sebagai berikut.

| Mean (mV) | SD (mV) | Class weight Normal | Class weight LBBB | Class weight RBBB |
|---|---|---|---|---|
| −0,0022455714 | 0,1777073711 | 0,383558 | 5,109034 | 5,073473 |

### Kohort model penelitian

Notebook 01, 03, dan 05 menggunakan kohort 6.560 rekaman. Dua puluh model penelitian yang dievaluasi pada notebook 06–08 dilatih dengan kohort 7.459 rekaman, yaitu 6.560 rekaman tersebut ditambah 899 rekaman perluasan (149 `NORM` tanpa `SR`, 60 `ILBBB`, dan 690 `IRBBB`). Hasil pada notebook 06–08 tidak mewakili model yang dilatih hanya dengan 6.560 rekaman.

Metadata dataset disertakan pada folder `dataset/`. File sinyal mentah diunduh dari sumber resmi mengikuti petunjuk pada [dataset/README.md](dataset/README.md).

## Instalasi

Python 3.11 diperlukan.

```powershell
py -3.11 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
.venv\Scripts\python.exe -m ipykernel install --sys-prefix --name ecg-skripsi --display-name "Python (ecg-skripsi)"
Copy-Item config.example.json config.json
```

Path dataset pada `config.json` mengarah ke folder `dataset/` dan dapat disesuaikan. Entri `research_runs` dan `research_run_folders` menunjuk ke artefak training 20 model penelitian. Artefak tersebut tidak disertakan dalam repository dan diperlukan oleh notebook 08 serta notebook 06 dan 07 dengan `SOURCE = "research"`.

## Penggunaan

```powershell
.venv\Scripts\python.exe -m jupyterlab
```

Notebook dijalankan berurutan dari 01. Training pada notebook 05 hanya dijalankan apabila `RUN_TRAINING = True`. Model yang dihasilkan dapat dievaluasi dan dikonversi melalui notebook 06 dan 07 dengan `SOURCE = "notebook"` dan `COHORT = "6560"`.

TensorFlow pada Windows berjalan menggunakan CPU. Penggunaan GPU NVIDIA memerlukan WSL2 atau Linux dengan `tensorflow[and-cuda]==2.20.0`.

## Reproducibility

- Pembentukan kohort memeriksa jumlah rekaman setiap kelas terhadap kohort penelitian.
- Mean dan SD data training diperiksa terhadap nilai acuan pada `reference/training_statistics.json`.
- Aturan pemilihan checkpoint diperiksa terhadap riwayat training 20 model penelitian.
- Hasil inference diperiksa terhadap prediksi yang tersimpan pada saat penelitian.

Weight hasil training ulang dapat berbeda dari model penelitian karena perbedaan perangkat dan versi library.
