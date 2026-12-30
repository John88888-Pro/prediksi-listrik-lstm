# Prediksi Konsumsi Energi Listrik Harian (Time-Series Forecasting)

Project Implementasi Artificial Intelligence (**IK2835**) — Semester 5
Program Studi Ilmu Komputer, FMIPA, Universitas HKBP Nommensen Pematangsiantar

- **Nama:** John Septiyadi Sinaga
- **NIM:** 2402050038
- **Dosen Pengampu:** Widya Astuti Sitopu, M.Kom.
- **Status:** Eksperimen Selesai (Tahap 0–8) — Siap Publikasi & Demo Pertemuan 15

## Ringkasan Proyek
Eksperimen peramalan deret waktu (*time-series forecasting*) rata-rata beban konsumsi listrik harian wilayah **PJM East (`PJME_hourly.csv`)** menggunakan **Jaringan Saraf Tiruan / Deep Learning (LSTM)** dibandingkan dengan **XGBoost Regressor berbasis *lag features*** serta dua *baseline naive*.

## Dataset & Temuan Kunci EDA
- **Sumber mentah:** `PJME_hourly.csv` — **145.366 baris**, rentang `2002-01-01 01:00` s.d. `2018-08-03 00:00` (0 *missing value*, 0 nilai `<= 0`).
- **Pembersihan:** pengurutan kronologis wajib, penggabungan **4 timestamp duplikat** akibat *Daylight Saving Time* (DST), serta penghapusan hari terakhir yang hanya memiliki 1 jam pengamatan (`2018-08-03`).
- **Dataset harian valid (>= 20 jam/hari):** **6,058 hari** (`2002-01-01` s.d. `2018-08-02`), rata-rata **32.079,55 MW** (terendah `19.769,04 MW` pada `2012-10-30`, tertinggi `52.229,83 MW` pada `2006-08-02`).
- **Pola mingguan:** hari kerja rata-rata **32.996,09 MW** vs akhir pekan **29.786,62 MW** (**10,8%** lebih tinggi di hari kerja).
- **Outlier:** 76 hari (`1,25%`) di luar `1.5×IQR` dipertahankan karena mencerminkan lonjakan/penurunan nyata.

## Metodologi Anti-Leakage
Pembagian data dilakukan secara **kronologis tanpa *shuffle*** (rasio 80:20, dengan 15% akhir blok 80% sebagai validasi):
- **Train (4,120 hari / 68.0%):** `2002-01-01` s.d. `2013-04-12`
- **Validation (726 hari / 12.0%):** `2013-04-13` s.d. `2015-04-08`
- **Test murni (1,212 hari / 20.0%):** `2015-04-09` s.d. `2018-08-02`

`MinMaxScaler` di-`fit` **hanya pada blok `Train`**. Seluruh fitur *rolling* pada XGBoost memakai `.shift(1)` sebelum `.rolling()`.

### Konfigurasi Model Terbaik (Dipilih Berdasarkan Validation Set)
- **LSTM Terbaik:** `LSTM-64 (1L)` | *lookback* = **30 hari** | units = `64` | 2-layer = `False` | dropout = `0.2` | lr = `0.001` | *best epoch* = `66/78`.
- **XGBoost Terbaik:** `max_depth=3`, `learning_rate=0.05`, `subsample=0.8`, `colsample_bytree=0.8`, `best_iteration=353`.

## Hasil Evaluasi pada Data Uji 20% Terakhir (Test Set Murni)

Model AI terbaik berdasarkan RMSE terendah pada *Test Set*: **LSTM (Tuned)** (`R² = 0.862`, `RMSE = 1779.9 MW`, `MAE = 1335.02 MW`, `MAPE = 4.24%`).

### 1. Evaluasi Regresi Keseluruhan
| Model | R2_Test | RMSE_MW | MAE_MW | MAPE_% | Penurunan_RMSE_vs_Naive_% | Target_R2 |
| --- | --- | --- | --- | --- | --- | --- |
| Naive t-1 | 0.7417 | 2434.97 | 1838.95 | 5.89 | 0.0 | BELUM (<0.80) |
| Seasonal Naive t-7 | 0.2195 | 4233.16 | 3145.43 | 9.83 | -73.85 | BELUM (<0.80) |
| XGBoost (Tuned) | 0.843 | 1898.58 | 1473.94 | 4.73 | 22.03 | LULUS (>=0.80) |
| LSTM (Tuned) | 0.862 | 1779.9 | 1335.02 | 4.24 | 26.9 | LULUS (>=0.80) |

### 2. Perbandingan R² Train / Val / Test (Cek Overfitting vs Underfitting)
| Model | R2_Train | R2_Val | R2_Test | Target_R2 |
| --- | --- | --- | --- | --- |
| Naive t-1 | nan | 0.7023 | 0.7417 | BELUM (<0.80) |
| Seasonal Naive t-7 | nan | 0.2487 | 0.2195 | BELUM (<0.80) |
| XGBoost (Tuned) | 0.9098 | 0.8326 | 0.843 | LULUS (>=0.80) |
| LSTM (LSTM-64 (1L)) | 0.8809 | 0.8513 | 0.862 | LULUS (>=0.80) |

### 3. Performa Khusus Deteksi Lonjakan Beban (Persentil 90 Train)
| Model | RMSE_Hari_Lonjakan_MW | MAE_Hari_Lonjakan_MW | Precision_Alert | Recall_Alert | F1_Alert |
| --- | --- | --- | --- | --- | --- |
| Naive t-1 | 3029.99 | 2386.8 | 0.63 | 0.624 | 0.627 |
| Seasonal Naive t-7 | 6770.92 | 5729.03 | 0.273 | 0.267 | 0.27 |
| XGBoost (Tuned) | 2467.12 | 2018.92 | 0.727 | 0.634 | 0.677 |
| LSTM (Tuned) | 2390.75 | 1976.57 | 0.753 | 0.634 | 0.688 |

## Pratinjau Visualisasi
![Aktual vs Prediksi Test Set](figures/08_aktual_vs_prediksi_penuh.png)
![Zoom 45 Hari Lonjakan Beban](figures/09_zoom_lonjakan_beban.png)
![Kurva Learning & Early Stopping](figures/07_kurva_loss_early_stopping.png)

## Struktur Repositori
```text
prediksi-listrik-lstm/
├── data/
│   ├── raw/                  # PJME_hourly.csv
│   └── processed/            # dataset bersih, prediksi, dan tabel evaluasi
├── notebooks/
│   └── eksperimen_lstm_vs_xgboost.ipynb
├── models/                   # lstm_model.keras, xgb_model.json, scaler (.pkl), metadata (.json)
├── figures/                  # 12 grafik resolusi tinggi (01 s.d. 12)
├── requirements.txt
└── README.md
```

## Cara Menjalankan Ulang
1. Buka `notebooks/eksperimen_lstm_vs_xgboost.ipynb` di Google Colab (atau Jupyter lokal setelah `pip install -r requirements.txt`).
2. Unggah `data/raw/PJME_hourly.csv` pada Sel 2 jika menjalankan di Google Colab.
3. Jalankan seluruh sel secara berurutan (**Run All**).
