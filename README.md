# Prediksi Konsumsi Energi Listrik Harian (Time-Series Forecasting)

Project Implementasi Artificial Intelligence (IK2835) — Semester 5
Program Studi Ilmu Komputer, FMIPA, Universitas HKBP Nommensen Pematangsiantar

- **Nama:** John Septiyadi Sinaga
- **NIM:** 2402050038
- **Dosen Pengampu:** Widya Astuti Sitopu, M.Kom.
- **Status:** Tahap 0 — Persiapan Workspace

## Deskripsi Singkat
Eksperimen peramalan deret waktu (*time-series forecasting*) konsumsi energi listrik menggunakan pendekatan **Deep Learning / Jaringan Saraf Tiruan (LSTM / MLP Regressor)** yang dibandingkan dengan **XGBoost berbasis lag features** serta *baseline naive*.

## Rancangan Metodologi
- **Sumber Data:** Dataset deret waktu numerik konsumsi daya listrik dari Kaggle / UCI Machine Learning (di atas 1.000 baris)
- **Skema Split:** Kronologis 80:20 (`shuffle=False`) untuk mencegah kebocoran data masa depan (*data leakage*)
- **Target Evaluasi:** $R^2$ Score $\ge 0.80$, memantau RMSE dan MAE, serta evaluasi *overfitting/underfitting*
- **Optimasi:** Variasi panjang *lookback window* dan *Early Stopping*

## Struktur Folder
- `data/raw/` — dataset asli sebelum diproses
- `data/processed/` — dataset bersih siap latih
- `notebooks/` — notebook eksperimen EDA, preprocessing, training, dan evaluasi
- `models/` — model terlatih dan objek scaler tersimpan
- `figures/` — visualisasi hasil eksperimen untuk artikel, laporan, dan presentasi