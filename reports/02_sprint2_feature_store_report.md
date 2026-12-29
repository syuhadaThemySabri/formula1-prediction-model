# Laporan Validasi Sprint 2: Dynamic Bayesian State-Space Engine & Anti-Leakage Checkpoint Feature Store

**Tanggal:** 29 Desember 2026  
**Cakupan Data Silver Penuh (`data/raw/`):** **156 akhir pekan** lintas **8 musim** (`2018–2020`: 41 ronde *warm-start* Q/R; **`2022–2026`: 115/115 ronde penuh = 575 sesi, 315.729 lap bersih + cuaca**), mencakup 100% kedua musim *Major Reset* (**2022**: 22/22 ronde & **2026**: 23/23 ronde, 22 mobil / 11 tim) serta seluruh era *ground-effect* **2023–2025** (70/70 ronde penuh).

| Musim | Ronde | Sesi | Baris `session_results` | Total Laps | Sumber Data |
| :---: | ---: | ---: | ---: | ---: | :--- |
| **2018** | 18 | 33 | 660 | — | Fast-F1 (Jolpica/Ergast *warm-start*) |
| **2019** | 15 | 28 | 558 | — | Fast-F1 (Jolpica/Ergast *warm-start*) |
| **2020** | 8 | 15 | 300 | — | Fast-F1 (Jolpica/Ergast *warm-start*) |
| **2022** | **22/22** | **110** | 2.200 | 59.565 | Fast-F1 Mirror (*Major Reset #1*) |
| **2023** | **22/22** | **110** | 2.213 | 59.059 | Fast-F1 + OpenF1 |
| **2024** | **24/24** | **120** | 2.397 | 64.101 | Fast-F1 + OpenF1 |
| **2025** | **24/24** | **120** | 2.399 | 64.953 | Fast-F1 + OpenF1 |
| **2026** | **23/23** | **115** | 2.529 | 68.051 | Fast-F1 + OpenF1 (*Major Reset #2*, 22 mobil) |
| **Total** | **156** | **651** | **13.256** | **315.729** | 100% tervalidasi skema Arrow & 0 duplikat PK |

---

## 1. Artefak Gold Feature Store (`data/processed/`)

Seluruh 6 tabel Gold berhasil dibangun secara deterministik melalui `python -m f1_predictor.features.build_dataset` dan tervalidasi bebas *data leakage*:

| File Gold (`data/processed/`) | Checkpoint | Baris | Ronde | Kolom | Target & Sinyal Inti |
| :--- | :---: | ---: | ---: | ---: | :--- |
| `latent_ratings.parquet` | Pre-Round | 3.165 | 156 | 21 | Pre-round causal prior $\mu, \sigma$ untuk Driver, Car, & Total (Quali + Race) |
| `features_cp0_preweekend.parquet` | `CP-0` | 3.165 | 156 | 67 | Zero weekend session data (`n_sessions_completed == 0`); seluruh 4 target |
| `features_cp_sprint_pole.parquet` | `CP-S1` | 492 | 24 | 64 | Sprint Weekends 2023–2026; pasca-FP1 (`target_sprint_pole`) |
| `features_cp_sprint_win.parquet` | `CP-S2` | 551 | 27 | 71 | Sprint Weekends 2022–2026; pasca-SQ + `sprint_grid_position` (`target_sprint_win`) |
| `features_cp_main_pole.parquet` | `CP-Q` | 3.103 | 153 | 66 | Pasca-FP1–FP3 (Normal) atau pasca-FP1+SQ+S (Sprint + flag *Split Parc Fermé*) |
| `features_cp_main_win.parquet` | `CP-R` | 3.103 | 153 | 73 | Pasca-Q + `grid_position`, `grid_penalty_places`, `grid × overtaking × wet` |

---

## 2. Validasi Dynamic Bayesian State-Space Engine (156 Ronde Penuh)

### 2.1 Visualisasi Trajektori Konstruktor & Inflasi Varians (*Regime Reset*)

![Dynamic Bayesian State-Space Trajectories](figures/bayesian_rating_trajectories.png)

- **Panel Atas:** Menangkap secara akurat seluruh narasi historis F1: dominasi Mercedes 2018–2020 → lonjakan Red Bull & Ferrari di *Major Reset 2022* → dominasi Red Bull 2023 → kebangkitan McLaren di 2024–2025 → pergeseran total menuju **Mercedes** & **Ferrari** di *Major Reset Active Aero 2026* serta masuknya **Cadillac** sebagai tim ke-11.
- **Panel Bawah:** Memperlihatkan lonjakan tegas $\sigma_{\text{car}}$ (~`0,90%`) pada *Major Reset* `2022` dan `2026`, diikuti konvergensi cepat dalam 3–4 balapan awal, sementara $\sigma_{\text{driver}}$ tetap rendah dan stabil lintas regulasi.

### 2.2 Proyeksi Prior Awal Musim 2027 (Pasca *Moderate Powertrain/Energy-Split Reset*)
Berdasarkan posterior akhir seluruh 23 ronde musim 2026 yang di-evolve ke Round 1 musim 2027 dengan *Moderate Reset* ($\gamma_{\text{car}} = 0.70$, $\sigma_{\text{noise, car}} = 0.55\%$):

| Driver | Tim | `driver_race_mu` (%) | `car_race_mu` (%) | `car_race_sigma` (%) | `total_race_mu` (%) | `total_quali_mu` (%) |
| :---: | :--- | ---: | ---: | ---: | ---: | ---: |
| **VER** | Red Bull Racing | **+0.674** | +0.644 | 0.583 | **+1.318** | +1.078 |
| **ANT** | Mercedes | +0.036 | **+1.034** | 0.593 | **+1.070** | +0.998 |
| **LEC** | Ferrari | +0.109 | +0.829 | 0.588 | **+0.939** | +0.613 |
| **NOR** | McLaren | +0.178 | +0.654 | 0.596 | **+0.832** | +0.904 |
| **RUS** | Mercedes | -0.206 | **+1.034** | 0.593 | **+0.828** | +1.009 |
| **HAM** | Ferrari | -0.031 | +0.829 | 0.588 | **+0.798** | +0.566 |
| **HAD** | Red Bull Racing | +0.109 | +0.644 | 0.583 | **+0.753** | +0.865 |
| **PIA** | McLaren | +0.068 | +0.654 | 0.596 | **+0.722** | +0.724 |

*Sorotan utama:* Dengan 156 ronde penuh, model secara tajam memisahkan kekuatan mobil terbaik 2026 (**Mercedes** `+1.034%`, **Ferrari** `+0.829%`, **McLaren** `+0.654%`, **Red Bull** `+0.644%`) dari keunggulan *driver skill* individu (**VER** `+0.674%`, **NOR** `+0.178%`, **GAS** `+0.170%`, **LEC** `+0.109%`), dengan `car_race_sigma ≈ 0.59%` siap menyerap pergeseran ICE `3150 MJ/h`, MGU-K `300/250/350 kW`, dan ADUO di awal musim 2027.

---

## 3. Verifikasi Anti-Data-Leakage & Testing (`pytest`)
Seluruh **41 test** lulus (`41 passed in 10.46s`) pada dataset penuh 156 ronde:
- [test_no_leakage.py](file:///d:/Project/Formula%201/tests/test_no_leakage.py): Uji mutasi kontrafaktual masa depan + integritas langsung seluruh 6 tabel Gold di `data/processed/`.
- [test_features.py](file:///d:/Project/Formula%201/tests/test_features.py): Verifikasi 2-tier regime reset, pemisahan driver/car, *Huber outlier*, *fuel correction*, *Rookie FP1*, dan *round-trip* feature store.
- [test_ingestion.py](file:///d:/Project/Formula%201/tests/test_ingestion.py): Seluruh 31 test skema & ingestion tetap lulus.

---

## 4. Kesiapan Masuk ke Sprint 3
Dataset Gold kini memuat **3.103 baris pembalap-balapan (153 Main Race, 153 Main Quali, 24 Sprint Quali, 27 Sprint Race)** dengan 100% cakupan penuh pada **kedua musim Stress Test Regime-Reset (`2022` dan `2026`)** — siap langsung masuk ke **Sprint 3 (Strong Baselines, Listwise GBDT + Temperature Scaling, DNF Post-Processing, Expanding-Window Backtest, & SHAP)**!
