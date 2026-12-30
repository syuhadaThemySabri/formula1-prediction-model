# F1 Race & Pole Position Predictor (2027 Live System)

Sistem prediksi probabilistik **end-to-end** untuk Formula 1 musim **2027** berbasis *Listwise Probabilistic Modeling*, *Dynamic Bayesian State-Space Ratings* dengan penanganan *Regime-Shift* (`2022`, `2026`, `2027`), serta arsitektur *Multi-Checkpoint* anti-data-leakage.

## Target Prediksi (4 Target)
1. **Sprint Pole Position** (*Sprint Qualifying* — khusus Sprint Weekend)
2. **Sprint Race Winner** (khusus Sprint Weekend)
3. **Main Pole Position** (*Main Qualifying*)
4. **Main Race Winner**

## Highlight Arsitektur & Regulasi 2027
- **Variable Grid Size ($N \in [18, 24]$):** Dirancang untuk mendukung perubahan grid dari 20 mobil (2018–2025) menjadi **22 mobil / 11 tim** pada era 2026–2027 (`FIA 2027 Sporting Regs Art. B2.2 & B2.4`).
- **2-Tier Regime-Reset Strategy:** Memisahkan *Major Reset* (`2022`, `2026`) vs *Moderate Powertrain/Energy-Split Reset* (`2027`: ICE fuel energy +5% ke `3150 MJ/h`, turbo `5.0 barA`, MGU-K tiered `300/250/350 kW`, ES `4.5 MJ`, serta upgrade ADUO). Lihat analisis lengkap di [`docs/2027_regulations_impact.md`](docs/2027_regulations_impact.md).
- **Multi-Checkpoint Snapshot:** Mendukung `CP-0` (*Pre-Weekend*), `CP-S1/CP-S2` (*Sprint Weekend*), `CP-Q` (*Pre-Qualifying*), dan `CP-R` (*Pre-Race*) tanpa kebocoran data masa depan.
- **Hybrid Fast-F1 + OpenF1 Ingestion:** Menggunakan Fast-F1 local cache (`data/cache/`) sebagai sumber utama (termasuk dukungan akun F1 TV via `F1_USERNAME`/`F1_PASSWORD`), dengan fallback otomatis ke OpenF1 Historical API (`>=2023`) agar pipeline tetap berjalan mulus tanpa kredensial F1 TV.

## Struktur Folder
```text
├── configs/                 # Konfigurasi musim, target, regime-reset, & parameter regulasi 2027
├── data/
│   ├── cache/               # Cache lokal Fast-F1 & OpenF1 (diabaikan git)
│   ├── external/            # Metadata sirkuit (circuits.csv)
│   ├── raw/                 # Tabel Silver Parquet tervalidasi per musim (diabaikan git)
│   └── processed/           # Feature store Gold per checkpoint (diabaikan git)
├── docs/                    # Studi dampak regulasi FIA 2027
├── models/                  # Artefak model terlatih (diabaikan git)
├── notebooks/               # Notebook EDA, Bayesian validation, & modeling (tereksekusi penuh)
├── reports/                 # Laporan audit, evaluasi, figures/, & notebook_outputs/ (grafik + tabel CSV)
├── src/f1_predictor/        # Kode modular (data, features, models, evaluation)
└── tests/                   # Unit & integration tests (pytest)
```

## Setup Environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

## Menjalankan Data Ingestion Pipeline
```powershell
# Menarik data secara inkremental (otomatis melewati sesi yang sudah tersimpan & sesi masa depan)
.\.venv\Scripts\python.exe -m f1_predictor.data.ingest --seasons 2026 --rounds 1 2

# Opsional: autentikasi F1 TV untuk akses penuh Fast-F1 Live Timing (termasuk historis 2018-2022)
.\.venv\Scripts\python.exe -m fastf1 auth f1tv --authenticate
```

## Menjalankan Feature Store & Dynamic Bayesian Ratings (Sprint 2)
```powershell
# Membangun latent_ratings.parquet dan 5 tabel checkpoint anti-leakage di data/processed/
.\.venv\Scripts\python.exe -m f1_predictor.features.build_dataset --start-season 2018 --end-season 2026

# Backfill historis resumable (aman rate limit)
.\.venv\Scripts\python.exe scripts/backfill_history.py --mode full-openf1 --seasons 2026 2025 2024 2023
.\.venv\Scripts\python.exe scripts/backfill_history.py --mode full-mirror --seasons 2022 2021
```

## Menjalankan Backtesting, Kalibrasi, & SHAP (Sprint 3)
```powershell
# Expanding-window backtest 2022-2026 (4 target × checkpoint), kalibrasi, SHAP, & ekspor model
.\.venv\Scripts\python.exe scripts/run_sprint3_backtest.py

# Menjalankan ulang seluruh notebook secara end-to-end (ekspor grafik PNG + tabel CSV ke reports/notebook_outputs/)
.\.venv\Scripts\python.exe scripts/execute_notebook.py notebooks/01_eda_data_audit.ipynb notebooks/02_bayesian_ratings_validation.ipynb notebooks/03_modeling_backtest_shap.ipynb notebooks/04_neural_set_ranker_ensemble_ablation.ipynb
```

## Menjalankan Neural Set-Ranker, Pooled Sprint Transfer, Ensemble & Ablations (Sprint 4)
```powershell
.\.venv\Scripts\python.exe -u scripts/run_sprint4_experiments.py
```

## Menjalankan Unit & Integration Tests
```powershell
.\.venv\Scripts\python.exe -m pytest -v
```

## Status Roadmap
- [x] **Phase 0:** Setup struktur proyek & virtual environment terisolasi
- [x] **Phase 1 (Sprint 1):** Studi Regulasi FIA 2027, Pipeline Ingestion Fast-F1/OpenF1, Metadata Sirkuit, & Audit Data Musim 2026
- [x] **Phase 2 (Sprint 2):** Dynamic Bayesian State-Space Ratings (2-Tier Regime Reset) & Anti-Leakage Checkpoint Feature Store (`CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, `CP-R`)
- [x] **Phase 3 (Sprint 3):** Strong Baselines (Heuristic + Plackett-Luce), Listwise LightGBM + Temperature Scaling + DNF Post-Processing, Expanding-Window Backtesting (`2022` & `2026` Stress Tests), & Exact TreeSHAP
- [x] **Phase 4 (Sprint 4):** Permutation-Equivariant Neural Set-Ranker (PyTorch/NumPy dual-backend), Pooled Main+Sprint Transfer Learning, Strictly Causal OOF Log-Opinion Pool Ensembles (`6/6 PROMOTE_ENSEMBLE`), & Formal Ablation Study
- [ ] **Phase 5 (Sprint 5):** Live 2027 Inference CLI & Portfolio Presentation
