# F1 Race & Pole Position Predictor (2027 Live System)

[![Python 3.15](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-55%2F55%20passing-16A34A)]()
[![Zero Leakage](https://img.shields.io/badge/Validation-Strict%20Causal%20Expanding%20Window-2563EB)]()
[![Grid Support](https://img.shields.io/badge/2027%20Grid-22%20Cars%20%2F%2011%20Teams-DC2626)]()

Sistem prediksi probabilistik **end-to-end** untuk Formula 1 musim **2027** berbasis **Listwise Multi-Family Ensembling** (*Heuristic*, *Plackett-Luce Conditional Logit*, *Listwise Softmax LightGBM*, dan *Permutation-Equivariant Self-Attention Neural Set-Ranker*), **Dynamic Bayesian State-Space Ratings** dengan mekanisme **2-Tier Regime Reset (`2022`, `2026`, `2027`)**, serta arsitektur **Multi-Checkpoint** anti-*data leakage* (`CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, `CP-R`).

---

## 1. Empat Target Prediksi & Arsitektur 5-Layer
1. **Sprint Pole Position** (`CP-S1` — *Post-FP1*, khusus Sprint Weekend)
2. **Sprint Race Winner** (`CP-S2` — *Post-Sprint Qualifying*, menggunakan *Pooled Main+Sprint Transfer*)
3. **Main Pole Position** (`CP-0` Pre-Weekend & `CP-Q` Pre-Qualifying)
4. **Main Race Winner** (`CP-0` Pre-Weekend & `CP-R` Pre-Race)

```text
[Layer 1: Ingestion]     Fast-F1 Local Cache + OpenF1 Historical Fallback -> Validated Silver Parquet (2018-2026, 156 GP, 315k+ Laps)
                                                        │
[Layer 2: State-Space]   Joint Kalman Driver vs Constructor Ratings + 2-Tier Regime Reset (Major 2022/2026, Moderate Powertrain 2027)
                                                        │
[Layer 3: Feature Store] Strict Causal Checkpoint Snapshots (CP-0, CP-S1, CP-S2, CP-Q, CP-R) + Fuel-Corrected FP Telemetry + Grid×Overtaking×Wet
                                                        │
[Layer 4: Listwise ML]   Heuristic + Plackett-Luce + Listwise-LGBM + Neural Set-Ranker (+ Pooled Main+Sprint Transfer) -> Causal Log-Opinion Pool
                                                        │
[Layer 5: Live 2027 CLI] `python -m f1_predictor.predict_2027` -> What-If Penalties/Wet -> Calibrated Probabilities + Exact TreeSHAP Cards
```

### Kesiapan Regulasi FIA 2027 (`docs/2027_regulations_impact.md`)
- **Variable Grid Size ($N \in [18, 24]$):** Seluruh model beroperasi secara *listwise softmax* per sesi — mulus bertransisi dari grid 20 mobil (`2018–2025`) ke **22 mobil / 11 tim** (`2026–2027`, *FIA 2027 Sporting Regs Art. B2.2 & B2.4*).
- **2-Tier Regime Reset:** Memisahkan *Major Reset* (`2022`, `2026`) vs *Moderate Powertrain/Energy-Split Reset* (`2027`: ICE fuel flow `+5%` ke `3150 MJ/h`, turbo `5.0 barA`, MGU-K tiered `300/250/350 kW`, ES `4.5 MJ`, ADUO upgrades).
- **Split Parc Fermé & Rookie FP1 Guardrail:** Penanganan kanonis sinyal Normal vs Sprint Weekend serta deteksi otomatis pembalap reguler yang melewatkan FP1 karena kuota wajib rookie.

---

## 2. Ringkasan Hasil Benchmark (`2022–2026`, Strict Causal Expanding Window)

Seluruh metrik dihitung ketat secara *out-of-fold* tanpa kebocoran masa depan (`115` balapan utama `2022–2026`, `18` sprint `2024–2026`). Uniform random baseline: `LL = 2.9957` (20 mobil) / `3.0910` (22 mobil).

| Task / Checkpoint | `N` | Best Single Model (LL) | **Causal-Ensemble LL** | Ensemble Brier / ECE | Top-1 / Top-3 | Guardrail Decision |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`CP-0` Main Pole** | 115 | Plackett-Luce (`1.7705`) | **`1.7569`** (`+0.0135`) | `0.7642 / 0.0062` | `35.7% / 79.1%` | **PROMOTE_ENSEMBLE** |
| **`CP-Q` Main Pole** | 115 | Listwise-LGBM (`1.6790`) | **`1.6387`** (`+0.0402`) | `0.7154 / 0.0033` | `43.5% / 78.3%` | **PROMOTE_ENSEMBLE** |
| **`CP-0` Main Win** | 115 | Heuristic (`1.5295`) | **`1.5211`** (`+0.0084`) | `0.6928 / 0.0067` | `46.1% / 80.9%` | **PROMOTE_ENSEMBLE** |
| **`CP-R` Main Win** | 115 | Listwise-LGBM (`1.2157`) | **`1.2140`** (`+0.0016`) | **`0.5704 / 0.0053`** | `56.5% / 92.2%` | **PROMOTE_ENSEMBLE** |
| **`CP-S1` Sprint Pole**\* | 18 | Heuristic (`1.8871`) | **`1.8840`** (`+0.0032`) | `0.8002 / 0.0129` | `27.8% / 72.2%` | **PROMOTE_ENSEMBLE** |
| **`CP-S2` Sprint Win**\* | 18 | Heuristic (`0.9932`) | **`0.9894`** (`+0.0038`) | **`0.4923 / 0.0189`** | **`72.2% / 94.4%`** | **PROMOTE_ENSEMBLE** |

*\*Model ML pada `CP-S1` & `CP-S2` menggunakan **Pooled Main + Sprint Transfer Learning** (menurunkan Log-Loss `Listwise-LGBM` sebesar `-0.257` di `CP-S1` dan `-0.230` di `CP-S2`).*

### Highlight Stress Test Musim Regulasi Baru `2026` (22 Mobil — Simulasi Langsung 2027)
- **`CP-R` Main Win (2026, `N=23`):** `Causal-Ensemble` mencapai **Top-1 = 69.6% (`16/23`)**, **Top-3 = 95.7% (`22/23`)**, **Brier = `0.5204`**, **MRR = `0.8315`** (`Listwise-LGBM` tunggal mencapai `LL = 1.0510` dan `LL = 0.8664` pada `2026 R1–R5` dengan `Top-3 = 100%`).
- **Formal Ablation Study (`CP-Q`):** Menghapus *FP Telemetry* memperburuk `2026 R1–R5` sebesar `+0.4790`, menghapus *2-Tier Regime-Reset Inflation* memperburuk `+0.1850` (`2026 R1–5`) & `+0.3324` (`2022 R1–5`), dan menghapus *Bayesian State-Space Ratings* memperburuk `+1.1101` (`2022 R1–5`).

![Sprint 4 Master Benchmark & Promotion Guardrail](reports/notebook_outputs/04_neural_ensemble_ablation/03_full_model_family_benchmark.png)

---

## 3. Quickstart Live 2027 Prediction CLI & What-If Simulator

### Setup Environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

### Menjalankan Prediksi Live 2027 & Skenario What-If
```powershell
# 1. Pre-Season / Round 1 2027 Forecast (22 mobil, Moderate Powertrain Reset, edit lineup di data/external/lineup_2027.csv)
.\.venv\Scripts\python.exe -m f1_predictor.predict_2027 --mode pre-season-2027 --round 1 --event "Australian Grand Prix"

# 2. Operasional Mingguan Live 2027 (auto-ingest sesi terbaru -> update Bayesian -> auto-detect checkpoint -> ekspor PNG/MD/CSV/JSON)
.\.venv\Scripts\python.exe -m f1_predictor.predict_2027 --mode live --season 2027 --round 1 --task auto

# 3. Replay Seluruh 6 Checkpoint pada Sprint Weekend 2026 R02 (Chinese GP)
.\.venv\Scripts\python.exe -m f1_predictor.predict_2027 --mode replay --season 2026 --round 2 --task all

# 4. Simulasi What-If: Penalti Grid Power Unit (+10) + Prakiraan Hujan
.\.venv\Scripts\python.exe -m f1_predictor.predict_2027 --mode replay --season 2026 --round 1 --task CP-R_main_win --grid-penalty RUS:+10 --force-wet
```

Setiap pemanggilan mengekspor paket lengkap ke `reports/predictions/<season>_R<round>_<task>/`:
- `prediction_card.png` (Top-10 Contenders + Konsensus 4 Model + Local Exact TreeSHAP Waterfall)
- `race_card.md` (ringkasan briefing balapan siap baca)
- `predictions.csv` & `predictions.json` (seluruh 22 mobil + *implied fair odds*)

---

## 4. Reproducibility & Executed Notebooks

Seluruh **5 notebook eksplorasi, validasi, eksperimen, & demo live** sudah **dieksekusi penuh (0 error)** dengan seluruh grafik (`.png`) & tabel (`.csv`) diekspor rapi ke **`reports/notebook_outputs/`**:

| Notebook | Cakupan | Folder Output Terpadu |
| :--- | :--- | :--- |
| [`01_eda_data_audit.ipynb`](notebooks/01_eda_data_audit.ipynb) | Multi-Season EDA (`2018–2026`, 156 GP), Grid→Win, DNF/Wet, Telemetri 2026 | `reports/notebook_outputs/01_eda/` |
| [`02_bayesian_ratings_validation.ipynb`](notebooks/02_bayesian_ratings_validation.ipynb) | Kalman Driver vs Car Disentanglement, 2-Tier Reset, Proyeksi 2027 R1, Anti-Leakage | `reports/notebook_outputs/02_bayesian_features/` |
| [`03_modeling_backtest_shap.ipynb`](notebooks/03_modeling_backtest_shap.ipynb) | Baselines vs Listwise-LGBM, Calibration, Error Analysis 2026, Exact TreeSHAP | `reports/notebook_outputs/03_modeling_backtest/` |
| [`04_neural_set_ranker_ensemble_ablation.ipynb`](notebooks/04_neural_set_ranker_ensemble_ablation.ipynb) | Neural Set-Ranker Attention, Pooled Sprint Transfer, Causal Ensemble, Ablation Study | `reports/notebook_outputs/04_neural_ensemble_ablation/` |
| [`05_live_2027_inference_showcase.ipynb`](notebooks/05_live_2027_inference_showcase.ipynb) | Live Sprint Replay, What-If Grid Penalty/Wet Simulator, & 2027 R1 Dry-Run | `reports/notebook_outputs/05_live_2027_demo/` |

### Menjalankan Pipeline Penuh & Automated Test Suite
```powershell
# Re-ingest historis / update data baru
.\.venv\Scripts\python.exe -m f1_predictor.data.ingest --seasons 2026 --rounds 1 2

# Bangun ulang Bayesian Ratings & Gold Checkpoint Feature Store
.\.venv\Scripts\python.exe -m f1_predictor.features.build_dataset --start-season 2018 --end-season 2026

# Jalankan ulang Backtesting Sprint 3 & Ensemble/Ablation Sprint 4
.\.venv\Scripts\python.exe scripts/run_sprint3_backtest.py
.\.venv\Scripts\python.exe -u scripts/run_sprint4_experiments.py

# Jalankan seluruh 55 unit, anti-leakage, gradient-check, & integration tests
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 5. Struktur Proyek
```text
├── configs/                  # Konfigurasi musim, target, regime-reset, & regulasi FIA 2027
├── data/
│   ├── cache/                # Cache lokal Fast-F1 & OpenF1 (diabaikan git)
│   ├── external/             # circuits.csv (37 sirkuit) & lineup_2027.csv (22 mobil / 11 tim)
│   ├── raw/                  # Silver Parquet per musim 2018–2026 (diabaikan git)
│   └── processed/            # Gold Feature Store & OOF predictions (diabaikan git)
├── docs/                     # Studi dampak regulasi FIA 2027 (2027_regulations_impact.md)
├── models/                   # sprint4_production_bundle.pkl & bayesian_state_2026.pkl (diabaikan git)
├── notebooks/                # 5 notebook DS tereksekusi penuh (01–05)
├── reports/
│   ├── notebook_outputs/     # Seluruh grafik PNG & tabel CSV terorganisir per notebook
│   ├── predictions/          # Output race prediction cards (PNG, MD, CSV, JSON)
│   └── 01..05_*_report.md    # Laporan teknis lengkap setiap sprint
├── scripts/                  # Backfill, runner eksperimen Sprint 3/4, & notebook executor
├── src/f1_predictor/         # Kode produksi modular (data, features, models, evaluation, predict_2027, reporting)
└── tests/                    # 55 automated unit, anti-leakage, gradient-check, & CLI tests
```

## Status Roadmap
- [x] **Phase 0:** Setup struktur proyek & virtual environment terisolasi
- [x] **Phase 1 (Sprint 1):** Studi Regulasi FIA 2027, Pipeline Ingestion Fast-F1/OpenF1, Metadata Sirkuit, & Audit Data Musim 2026
- [x] **Phase 2 (Sprint 2):** Dynamic Bayesian State-Space Ratings (2-Tier Regime Reset) & Anti-Leakage Checkpoint Feature Store (`CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, `CP-R`)
- [x] **Phase 3 (Sprint 3):** Strong Baselines (Heuristic + Plackett-Luce), Listwise LightGBM + Temperature Scaling + DNF Post-Processing, Expanding-Window Backtesting (`2022` & `2026` Stress Tests), & Exact TreeSHAP
- [x] **Phase 4 (Sprint 4):** Permutation-Equivariant Neural Set-Ranker (PyTorch/NumPy dual-backend), Pooled Main+Sprint Transfer Learning, Strictly Causal OOF Log-Opinion Pool Ensembles (`6/6 PROMOTE_ENSEMBLE`), & Formal Ablation Study
- [x] **Phase 5 (Sprint 5):** Live 2027 Inference CLI, What-If Grid Penalty & Wet Simulator, Automated Visual Prediction Cards + TreeSHAP Briefings, & Final Portfolio Presentation
