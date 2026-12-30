# F1 Race & Pole Position Predictor (2027 Live System)

[![Python 3.15](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-57%2F57%20passing-16A34A)]()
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
[Layer 5: Live 2027 CLI] .\f1 pre / live / retrain / replay -> What-If Penalties/Wet -> Calibrated Probabilities + Exact TreeSHAP Cards
```

### Kesiapan Regulasi FIA 2027 (`docs/2027_regulations_impact.md`)
- **Variable Grid Size ($N \in [18, 24]$):** Seluruh model beroperasi secara *listwise softmax* per sesi — mulus bertransisi dari grid 20 mobil (`2018–2025`) ke **22 mobil / 11 tim** (`2026–2027`, *FIA 2027 Sporting Regs Art. B2.2 & B2.4*).
- **2-Tier Regime Reset:** Memisahkan *Major Reset* (`2022`, `2026`) vs *Moderate Powertrain/Energy-Split Reset* (`2027`: ICE fuel flow `+5%` ke `3150 MJ/h`, turbo `5.0 barA`, MGU-K tiered `300/250/350 kW`, ES `4.5 MJ`, ADUO upgrades).
- **Split Parc Fermé & Rookie FP1 Guardrail:** Penanganan kanonis sinyal Normal vs Sprint Weekend serta deteksi otomatis pembalap reguler yang melewatkan FP1 karena kuota wajib rookie.

---

## 2. Rutinitas Operasional Mingguan Musim 2027 (Command CLI `.\f1`)

### Setup Environment (Sekali Saja — Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

### Alur Rutinitas Mingguan (Dari Seri ke Seri)

| Waktu | Tujuan | Command |
| :--- | :--- | :--- |
| **Kamis (Sebelum FP1 Seri ke-`r`)** | Prediksi awal *Pre-Weekend* (`CP-0` Pole & Win; update lineup jika ada di `data/external/lineup_2027.csv`) | `.\f1 pre 1` *(atau mis. `.\f1 pre 6 monaco`)* |
| **Jumat (Setelah FP1 / FP2)** | Tarik telemetri FP terbaru → update fitur checkpoint → prediksi *Sprint Pole* (`CP-S1`) / *Main Pole* (`CP-Q`) | `.\f1 live 1` |
| **Sabtu (Setelah SQ / FP3 / Quali)** | Tarik sesi kualifikasi terbaru → prediksi *Sprint Win* (`CP-S2`) atau *Main Race Winner* (`CP-R`) | `.\f1 live 1` |
| **Senin (Setelah Race Selesai)** | **Tarik hasil Race terakhir + Update Bayesian Ratings + Fast Retrain seluruh model (~25 detik)** | `.\f1 retrain 2027` |
| **Jumat / Sabtu Seri Berikutnya (`r+1`)** | Tarik sesi terbaru seri berikutnya & prediksi memakai model terbaru | `.\f1 live 2` |

*(Tips: Jika lupa menjalankan `.\f1 retrain 2027` di hari Senin, cukup tambahkan flag `-r` saat prediksi seri berikutnya: **`.\f1 live 2 -r`** — otomatis menarik sesi selesai sebelumnya, retrain kausal, lalu memprediksi seri ke-2.)*

### Command Tambahan (Strategi Pit Stop, Replay, What-If, & Daftar Sirkuit)
```powershell
# Briefing lengkap Strategi Pit Stop, Pilihan Ban, Race Pace per Lap, & Proyeksi Waktu Kualifikasi
.\f1 strategy 2026 2
.\f1 strategy 2027 1 australia

# Replay 1 balapan historis atau seluruh 6 checkpoint Sprint Weekend
.\f1 replay 2026 2
.\f1 replay 2026 2 all

# Simulasi What-If: Penalti Grid Power Unit (-p) + Prakiraan Hujan (-w)
.\f1 replay 2026 1 -p RUS:+10 -w
.\f1 live 1 -p VER:+5 -w

# Lihat daftar kode sirkuit singkat yang tersedia untuk `.\f1 pre` / `.\f1 strategy`
.\f1 circuits
```
*(Catatan: `.\f1 ...` langsung berjalan otomatis memakai `.venv` tanpa perlu aktivasi. Jika `.venv` sedang aktif di terminal, cukup ketik `f1 pre 1`, `f1 live 1`, `f1 strategy 2026 2`, `f1 retrain 2027`, dst.)*

Setiap eksekusi prediksi otomatis dikelompokkan rapi per **Musim → Ronde → Sesi** di `reports/predictions/<season>/R<round>_<Event>/<Session>/` (mis. `reports/predictions/2027/R01_Australian_Grand_Prix/CP-0_Main_Race_Winner/`):
- `report.pdf` (dokumen editorial cetak A4 berbahasa Inggris berbasis HTML5+SVG yang dipisahkan spesifik per jenis sesi tanpa redundansi: **Qualifying 4 halaman** [Briefing Pole, Klasemen 22 Mobil + Proyeksi Waktu Lap, Peta Cut-Off Q1/Q2/Q3 & Duel Rekan Setim, SHAP + Glosarium]; **Main Race 5 halaman** [Briefing Balapan, Klasemen 22 Mobil + Podium %, Strategi Pit Stop Pirelli & Sisa Ban, Telemetri Detail Race Pace per Lap & Gap Kumulatif, SHAP + Glosarium]; **Sprint Race 4 halaman** [Briefing 100 km, Klasemen 22 Mobil, Kurva Crossover Soft vs Medium Stint Tunggal, SHAP + Glosarium])
- `prediction_card.png` (Top-10 Contenders + Konsensus Model + Local Exact TreeSHAP dengan nama formal & keterangan singkatan)
- `race_card.md` (ringkasan briefing balapan siap baca termasuk tabel strategi & proyeksi kualifikasi)
- `predictions.csv` & `predictions.json` (seluruh 22 mobil, *implied fair odds*, rencana pit stop, dan proyeksi waktu kualifikasi)

---

## 3. Ringkasan Hasil Benchmark (`2022–2026`, Strict Causal Expanding Window)

Seluruh metrik dihitung ketat secara *out-of-fold* tanpa kebocoran masa depan (`115` balapan utama `2022–2026`, `18` sprint `2024–2026`). Uniform random baseline: `LL = 2.9957` (20 mobil) / `3.0910` (22 mobil).

| Task / Checkpoint | `N` | Best Single Model (LL) | **Causal-Ensemble LL** | Ensemble Brier / ECE | Top-1 / Top-3 | Guardrail Decision |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`CP-0` Main Pole** | 115 | Plackett-Luce (`1.7705`) | **`1.7569`** (`+0.0135`) | `0.7642 / 0.0062` | `35.7% / 79.1%` | **PROMOTE_ENSEMBLE** |
| **`CP-Q` Main Pole** | 115 | Listwise-LGBM (`1.6790`) | **`1.6387`** (`+0.0402`) | `0.7154 / 0.0033` | `43.5% / 78.3%` | **PROMOTE_ENSEMBLE** |
| **`CP-0` Main Win** | 115 | Heuristic (`1.5295`) | **`1.5211`** (`+0.0084`) | `0.6928 / 0.0067` | `46.1% / 80.9%` | **PROMOTE_ENSEMBLE** |
| **`CP-R` Main Win** | 115 | Listwise-LGBM (`1.2157`) | **`1.1878`** (`+0.0279`*, 5-Model+Strategy) | **`0.5655 / 0.0094`** | `53.0% / 93.0%` | **PROMOTE_5MODEL_ENSEMBLE** |
| **`CP-S1` Sprint Pole**\* | 18 | Heuristic (`1.8871`) | **`1.8840`** (`+0.0032`) | `0.8002 / 0.0129` | `27.8% / 72.2%` | **PROMOTE_ENSEMBLE** |
| **`CP-S2` Sprint Win**\* | 18 | Heuristic (`0.9932`) | **`0.9894`** (`+0.0038`) | **`0.4923 / 0.0189`** | **`72.2% / 94.4%`** | **PROMOTE_ENSEMBLE** |

*\*Model ML pada `CP-S1` & `CP-S2` menggunakan **Pooled Main + Sprint Transfer Learning** (menurunkan Log-Loss `Listwise-LGBM` sebesar `-0.257` di `CP-S1` dan `-0.230` di `CP-S2`). Pada `CP-R Main Win`, penambahan **Strategy-MonteCarlo** (simulasi fisika pit stop, degradasi kompon ban, lalu lintas, & Safety Car dengan bobot kausal `16.2%`) menurunkan Log-Loss OOF dari `1.2140` → **`1.1878`** (`-0.0262` keseluruhan, **`-0.1042`** pada 49 balapan upset non-pole, dan **`-0.0278`** pada musim regulasi baru 2026). Prediksi waktu lap pole kualifikasi (`CP-Q`, `N=137`) mencapai median error **`0.618 detik`**, dan optimasi pit stop pertama mencapai median error **`4.0 lap`**.*

### Highlight Stress Test Musim Regulasi Baru `2026` (22 Mobil — Simulasi Langsung 2027)
- **`CP-R` Main Win (2026, `N=23`):** `Causal-Ensemble` mencapai **Top-1 = 69.6% (`16/23`)**, **Top-3 = 95.7% (`22/23`)**, **Brier = `0.5204`**, **MRR = `0.8315`** (`Listwise-LGBM` tunggal mencapai `LL = 1.0510` dan `LL = 0.8664` pada `2026 R1–R5` dengan `Top-3 = 100%`).
- **Formal Ablation Study (`CP-Q`):** Menghapus *FP Telemetry* memperburuk `2026 R1–R5` sebesar `+0.4790`, menghapus *2-Tier Regime-Reset Inflation* memperburuk `+0.1850` (`2026 R1–5`) & `+0.3324` (`2022 R1–5`), dan menghapus *Bayesian State-Space Ratings* memperburuk `+1.1101` (`2022 R1–5`).

![Master Benchmark & Promotion Guardrail](reports/notebook_outputs/04_neural_ensemble_ablation/03_full_model_family_benchmark.png)

---

## 4. Executed Notebooks & Reproducibility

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
# Re-ingest historis / update data baru secara manual
.\.venv\Scripts\python.exe -m f1_predictor.data.ingest --seasons 2026 --rounds 1 2

# Bangun ulang Bayesian Ratings & Gold Checkpoint Feature Store
.\.venv\Scripts\python.exe -m f1_predictor.features.build_dataset --start-season 2018 --end-season 2026

# Jalankan ulang Full Backtesting, Ensemble, & Ablation Study
.\.venv\Scripts\python.exe scripts/run_sprint3_backtest.py
.\.venv\Scripts\python.exe -u scripts/run_sprint4_experiments.py

# Jalankan seluruh 60 unit, strategy, anti-leakage, gradient-check, & CLI tests
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 5. Struktur Proyek
```text
├── f1.cmd                    # Wrapper CLI singkat (.\f1 pre / live / strategy / retrain / replay / circuits)
├── configs/                  # Konfigurasi musim, target, regime-reset, & regulasi FIA 2027
├── data/
│   ├── cache/                # Cache lokal Fast-F1 & OpenF1 (diabaikan git)
│   ├── external/             # circuits.csv (37 sirkuit) & lineup_2027.csv (22 mobil / 11 tim)
│   ├── raw/                  # Silver Parquet per musim 2018–2026 (diabaikan git)
│   └── processed/            # Gold Feature Store & OOF predictions (diabaikan git)
├── docs/                     # Studi dampak regulasi FIA 2027 (2027_regulations_impact.md)
├── models/                   # Bundle produksi terlatih & Bayesian state cache (diabaikan git)
├── notebooks/                # 5 notebook analisis & eksperimen tereksekusi penuh (01–05)
├── reports/
│   ├── notebook_outputs/     # Seluruh grafik PNG & tabel CSV terorganisir per notebook
│   ├── predictions/          # Output prediksi terstruktur <musim>/R<ronde>_<Event>/<sesi>/ (PDF, PNG, MD, CSV, JSON)
│   └── 01..05_*.md           # Laporan teknis lengkap
├── scripts/                  # Backfill, runner evaluasi/ablation, & notebook executor
├── src/f1_predictor/         # Kode produksi modular (data, features, models, strategy, evaluation, cli, predict_2027, feature_labels, pdf_report, reporting)
└── tests/                    # 60 automated unit, strategy, anti-leakage, gradient-check, & CLI tests
```
