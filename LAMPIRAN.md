# Rencana Lampiran A–E (INT3)

Lampiran dirujuk dari Bab 3, Bab 5, dan Bab 6 INT3. Jalur relatif terhadap folder `Skripsi V2`. Berkas bertanda **(konfirmasi)** belum dibuka satu per satu pada sesi ini; pastikan isinya sebelum dilampirkan.

| Lampiran | Judul usulan | Isi | Berkas sumber | Dirujuk di |
|---|---|---|---|---|
| A | Manifest kohort dan audit seleksi SPH | Daftar ID per kohort dan kelas (778 / 14.575 / 2.808), aturan ambang 50, konflik label, duplikasi SPH (13.905 → 13.793 Normal, 84 → 83 LBBB, 709 → 699 RBBB) | `Model/ecg-*-local/cohort/build_cohort.py` dan keluarannya **(konfirmasi lokasi CSV manifest)** | Bab 3.4.1 |
| B | Audit prapemrosesan dan pelatihan | Penyampelan ulang polifase 500→100 Hz (Kaiser β = 5), statistik normalisasi 7.459 rekaman, kuota paparan per epoch, bobot kelas, dropout | `Model/ecg-*-local/preprocessing/`, `training/`, `configs/`, `PROTOCOL.md` | Bab 3.4.2, 3.5.1 |
| C | Prosedur pembandingan keluaran dan register paritas | Ambang argmax ≥ 99,5% dan selisih ≤ 0,005; 60 kombinasi (28 dipakai ulang, 32 baru; 50 program ukur, 10 antarmuka) | `output/ecg_phone_inference_20261124/inferensi_hp_per_sesi.csv`, `output/ecg_gru_mobile_20261125/inferensi_gru_hp.csv`, `output/artefak_ecg_ui_batch_20261202_v15/REKAP_BATCH.json` **(konfirmasi register 60 kombinasi)** | Bab 3.6.1, 6.2.2, Tabel 6.17 |
| D | Log sesi Batch dan sesi fisik | 12 sesi Batch (durasi per panggilan/rekaman, PSS), 16 sesi fisik + 7 percobaan terhenti (slot, jeda, alasan) | `output/ecg_phone_inference_20261124/`, `output/artefak_ecg_stream_e04_20261203/MANIFES_STREAM.json`, `REKAP_STREAM.csv`, `AUDIT_BLOK_*.json`, `VERIFIKASI_AKHIR.json` | Bab 3.6.3–3.6.4, 6.4, 6.5 |
| E | Metrik per seed dan uji berpasangan | Macro-F1, recall, FP per seed; uji t, IK 95%, Wilcoxon | `output/lstm_concat_pool_20261124/perbandingan_model_per_seed.csv`, `output/ecg_gru_mobile_20261125/klasifikasi_gru_per_seed.csv`, `UJI_BERPASANGAN_INT3.csv/.md`, `uji_berpasangan_int3.py` | Bab 3.6.2, 6.3, Tabel 6.19 |

Bentuk lampiran di naskah: satu halaman ringkasan per lampiran (tabel isi + sidik SHA-256 berkas), sedangkan berkas lengkapnya disertakan di repositori (lihat README draf). Ini juga syarat KN‑08 berubah dari "belum diperiksa" menjadi dapat diperiksa.
