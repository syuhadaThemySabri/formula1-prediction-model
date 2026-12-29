# Laporan Validasi Sprint 2: Dynamic Bayesian State-Space Engine & Anti-Leakage Checkpoint Feature Store

**Tanggal:** 29 Desember 2026  
**Cakupan Data Silver Aktif (`data/raw/`):** 52 akhir pekan lintas 6 musim (`2018`, `2019`, `2020`, `2022`, `2025`, `2026`), termasuk dua musim *Major Reset* (`2022` & `2026`), dua musim *full telemetry* era modern (`2022` via Fast-F1 Mirror; `2025–2026` via OpenF1), dan format grid baru **22 mobil / 11 tim** pada musim 2026.

---

## 1. Artefak Gold Feature Store (`data/processed/`)

Seluruh 6 tabel Gold berhasil dibangun secara deterministik melalui `python -m f1_predictor.features.build_dataset` dan tervalidasi bebas *data leakage*:

| File Gold (`data/processed/`) | Checkpoint | Baris | Ronde | Kolom | Target & Sinyal Inti |
| :--- | :---: | ---: | ---: | ---: | :--- |
| `latent_ratings.parquet` | Pre-Round | 1.048 | 52 | 21 | Pre-round causal prior $\mu, \sigma$ untuk Driver, Car, & Total (Quali + Race) |
| `features_cp0_preweekend.parquet` | `CP-0` | 1.048 | 52 | 67 | Zero weekend session data (`n_sessions_completed == 0`); seluruh 4 target |
| `features_cp_sprint_pole.parquet` | `CP-S1` | 64 | 3 | 64 | Sprint Weekends saja; pasca-FP1 (`target_sprint_pole`) |
| `features_cp_sprint_win.parquet` | `CP-S2` | 84 | 4 | 71 | Sprint Weekends saja; pasca-SQ + `sprint_grid_position` (`target_sprint_win`) |
| `features_cp_main_pole.parquet` | `CP-Q` | 986 | 49 | 66 | Pasca-FP1–FP3 (Normal) atau pasca-FP1+SQ+S (Sprint + flag *Split Parc Fermé*) |
| `features_cp_main_win.parquet` | `CP-R` | 988 | 49 | 73 | Pasca-Q + `grid_position`, `grid_penalty_places`, `grid × overtaking × wet` |

---

## 2. Validasi Dynamic Bayesian State-Space Engine

### 2.1 Visualisasi Trajektori Konstruktor & Inflasi Varians (*Regime Reset*)

![Dynamic Bayesian State-Space Trajectories](figures/bayesian_rating_trajectories.png)

- **Panel Atas:** Memperlihatkan konvergensi kekuatan konstruktor lintas era (`mercedes`, `ferrari`, `red_bull`, `mclaren`, `aston_martin`, `cadillac`), termasuk kemampuan model beradaptasi cepat terhadap kebangkitan **Mercedes** & **Ferrari** di awal era Active Aero **2026** serta inisialisasi berketidakpastian tinggi bagi tim baru **Cadillac**.
- **Panel Bawah:** Memperlihatkan lonjakan terukur pada ketidakpastian epistemik mobil ($\sigma_{\text{car}}$) tepat saat memasuki musim *Major Reset* (`2022` dan `2026`), lalu menyusut cepat dalam 3–4 balapan awal seiring masuknya data pace bersih, sementara ketidakpastian skill pembalap ($\sigma_{\text{driver}}$) tetap stabil lintas regulasi.

### 2.2 Proyeksi Prior Awal Musim 2027 (Pasca *Moderate Powertrain/Energy-Split Reset*)
Dengan mengaplikasikan kalibrasi *Moderate Reset 2027* ($\gamma_{\text{car}} = 0.70$, $\sigma_{\text{noise, car}} = 0.55\%$) di atas posterior akhir data 2026:

| Driver | Tim | `driver_race_mu` (%) | `car_race_mu` (%) | `car_race_sigma` (%) | `total_race_mu` (%) | `total_quali_mu` (%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **RUS** | Mercedes | -0.023 | +1.229 | 0.587 | **+1.206** | +1.091 |
| **PIA** | McLaren | +0.199 | +0.993 | 0.589 | **+1.192** | +0.985 |
| **ANT** | Mercedes | -0.087 | +1.229 | 0.587 | **+1.142** | +1.052 |
| **NOR** | McLaren | +0.080 | +0.993 | 0.589 | **+1.072** | +0.939 |
| **LEC** | Ferrari | +0.179 | +0.859 | 0.579 | **+1.038** | +0.928 |
| **HAM** | Ferrari | +0.032 | +0.859 | 0.579 | **+0.891** | +0.829 |
| **VER** | Red Bull Racing | **+0.326** | +0.331 | 0.581 | **+0.657** | +0.719 |

*Sorotan utama:* Model secara otomatis memisahkan skill pembalap tertinggi di grid (**VER** `+0.326%`, **PIA** `+0.199%`, **LEC** `+0.179%`) dari kecepatan sasis/PU 2026 (**Mercedes** `+1.229%`, **McLaren** `+0.993%`, **Ferrari** `+0.859%`), sambil menaikkan `car_race_sigma` menjadi `~0.58%` untuk menyerap pergeseran ICE `3150 MJ/h` + MGU-K `300/250/350 kW` + upgrade ADUO di awal 2027.

---

## 3. Verifikasi Anti-Data-Leakage & Testing (`pytest`)
Seluruh **41 test** lulus (`41 passed in 8.15s`):
- [test_no_leakage.py](file:///d:/Project/Formula%201/tests/test_no_leakage.py): Uji mutasi kontrafaktual masa depan memastikan seluruh fitur di `CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, dan `CP-R` serta `latent_ratings` **identik bit-for-bit** ketika sesi atau ronde di masa depan diubah ekstrem, plus verifikasi langsung atas file Gold Parquet di `data/processed/`.
- [test_features.py](file:///d:/Project/Formula%201/tests/test_features.py): Memvalidasi hirarki 2-tier regime reset (`Major > Moderate > Normal`), pemisahan driver vs car + perpindahan tim, ketahanan *Huber outlier scaling*, koreksi bahan bakar dinamis (290 km vs 305 km), deteksi *Rookie FP1* (`B1.7.3`), dan *round-trip* feature store.
- [test_ingestion.py](file:///d:/Project/Formula%201/tests/test_ingestion.py): Memvalidasi skema Arrow/Parquet, primary key, Normal vs Sprint Weekend, dan fallback OpenF1.

---

## 4. Catatan Sebelum Masuk ke Sprint 3 (Modeling & Backtesting)
Dataset Gold saat ini sudah siap pakai dan teruji end-to-end pada 52 ronde lintas 2018–2026. Untuk memaksimalkan jumlah sampel training model Listwise GBDT & uji stres penuh musim 2022 & 2026 di Sprint 3, Anda dapat melengkapi ronde historis tersisa secara *resumable* menggunakan [backfill_history.py](file:///d:/Project/Formula%201/scripts/backfill_history.py) lalu menjalankan ulang `python -m f1_predictor.features.build_dataset`.
