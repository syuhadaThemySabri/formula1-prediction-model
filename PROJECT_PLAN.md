# Project Plan: SOTA Probabilistic Formula 1 Predictor (2027 Live System)

## 1. Ringkasan Eksekutif & Tujuan Portfolio

Proyek ini bertujuan membangun sistem prediksi probabilistik **end-to-end** untuk setiap balapan Formula 1 pada **musim 2027**, dilatih menggunakan data historis **2018–2026** dan diperbarui secara inkremental (*online/rolling update*) sepanjang musim 2027.

### Target Prediksi Utama (4 Target)
1. **Sprint Pole Position** (*Sprint Qualifying* winner — khusus Sprint Weekend)
2. **Sprint Race Winner** (khusus Sprint Weekend)
3. **Main Pole Position** (*Main Qualifying* winner)
4. **Main Race Winner**

### Nilai Jual SOTA (State of the Art) untuk Portfolio Data Science
- **Listwise Probabilistic Framing:** Memodelkan kompetisi antar seluruh pembalap di grid secara simultan (**variable grid size $N \in [18, 24]$** — 20 pembalap pada 2018–2025 dan **22 pembalap / 11 tim** pada era 2026–2027 sesuai FIA Regulasi 2027 Art. B2.2 & B2.4), menghasilkan distribusi probabilitas yang berjumlah 100% per sesi, bukan klasifikasi biner independen.
- **Explicit Tiered Regime-Shift Handling (2022, 2026, 2027):** Memisahkan kekuatan *Driver* (relatif stabil lintas regulasi) dan *Constructor/Power Unit* melalui *Dynamic Bayesian State-Space Rating* dengan **2 tingkat *variance inflation / prior reset***: *Major Reset* (`2022`, `2026`) dan *Moderate Powertrain/Energy-Split Reset* (`2027`, lihat `docs/2027_regulations_impact.md`).
- **Multi-Checkpoint + Pre-Weekend Architecture:** Mendukung prediksi awal (*Pre-Weekend*) hingga pembaruan bertahap mengikuti alur sesi resmi (termasuk perbedaan format Normal Weekend vs Sprint Weekend) tanpa *data leakage*.
- **Strict Temporal Backtesting & Calibration:** Evaluasi kronologis (*expanding window*) dengan uji stres khusus pada musim transisi regulasi **2022** dan **2026**, menggunakan metrik probabilistik (**Log-Loss**, **Brier Score**, **ECE**, **Information Gain antar-checkpoint**) serta interpretabilitas **SHAP**.

---

## 2. Arsitektur Checkpoint: Pre-Weekend, Normal Weekend, & Sprint Weekend

Di F1 modern, jumlah sesi latihan bebas (*Free Practice*) berbeda drastis antara **Normal Weekend** (3 FP) dan **Sprint Weekend** (1 FP sebelum Sprint Quali, lalu Sprint Race sebelum Main Quali). Oleh karena itu, pipeline dirancang berbasis **Checkpoint Snapshot** di mana setiap prediksi hanya boleh mengakses data yang sudah resmi selesai sebelum checkpoint tersebut.

### 2.1 Matriks Checkpoint & Ketersediaan Data

| Mode / Checkpoint | Kapan Dijalankan | Target yang Diprediksi | Informasi Sesi Weekend yang Tersedia | Informasi Historis & Eksternal |
| :--- | :--- | :--- | :--- | :--- |
| **CP-0: Pre-Weekend** | Kamis / sebelum FP1 | Semua target weekend (Sprint Pole, Sprint Win, Main Pole, Main Win) | *Tidak ada* | Bayesian rating ($\mu, \sigma$), rolling form, histori sirkuit, spek ban Pirelli, prakiraan cuaca, penalti grid awal (jika ada) |
| **CP-S1: Pre-Sprint Quali** *(Sprint)* | Setelah **FP1** selesai | **Sprint Pole** (+ update awal Sprint Win) | **FP1** (short-run & long-run pace, speed trap, cuaca FP1) | Semua fitur CP-0 |
| **CP-S2: Pre-Sprint Race** *(Sprint)* | Setelah **Sprint Quali** selesai | **Sprint Winner** | FP1 + **Sprint Quali** (Grid Sprint aktual, gap SQ3 ke Pole, teammate delta) | Semua fitur CP-0 + penalti grid Sprint |
| **CP-Q: Pre-Main Quali** *(Normal)* | Setelah **FP1, FP2, FP3** selesai | **Main Pole** (+ update awal Main Win) | **FP1–FP3** (short-run pace FP3/FP2, long-run pace FP2, tyre deg, kondisi trek terbaru) | Semua fitur CP-0 |
| **CP-Q: Pre-Main Quali** *(Sprint)* | Setelah **Sprint Race** selesai | **Main Pole** (+ update awal Main Win) | FP1 + **Sprint Quali** + **Sprint Race** (pace kompetitif sesungguhnya; catatan: *Split Parc Fermé* B3.5.1 membuka kembali perubahan setup antara Sprint & Main Quali) | Semua fitur CP-0 |
| **CP-R: Pre-Main Race** *(Normal & Sprint)* | Setelah **Main Quali** selesai | **Main Race Winner** | Semua FP + *(SQ & Sprint jika ada)* + **Main Quali** (Grid aktual termasuk penalti, gap Q3 ke Pole) | Semua fitur CP-0 + prakiraan cuaca Race |

### 2.2 Cara Menangani Perbedaan Jumlah FP (Normal vs Sprint) secara Bersih
Alih-alih membiarkan banyak nilai `NaN` yang membingungkan model saat FP2/FP3 tidak ada di Sprint Weekend, fitur sesi akhir pekan diagregasi ke **representasi kanonis (*unified session signals*)** ditambah fitur indikator konteks:
- `best_quali_sim_gap_pct`: Gap `%` ke lap tercepat dari sesi simulasi kualifikasi terakhir yang tersedia (FP3/FP2 di Normal; FP1 atau Sprint Quali di Sprint).
- `long_run_pace_gap_pct`: Median *fuel-corrected clean lap* relatif terhadap field (FP2 di Normal; FP1/Sprint Race di Sprint).
- `n_practice_laps_completed`: Jumlah lap representatif yang sudah dijalani pembalap (mengukur tingkat kepercayaan/reliabilitas sinyal sesi berjalan).
- `is_sprint_weekend` & `checkpoint_stage`: Indikator eksplisit agar model tahu bobot ketidakpastian antar-format.

> **Keuntungan menyertakan CP-0 (Pre-Weekend):** Selain memberi gambaran awal sebelum mobil turun ke trek, kita bisa menghitung **Information Gain** ($\Delta \text{Log-Loss}$) dari `CP-0 → CP-Q → CP-R` untuk membuktikan secara kuantitatif seberapa besar nilai tambah data telemetri/lap Fast-F1 terhadap akurasi prediksi.

---

## 3. Arsitektur Data & Storage (Bronze → Silver → Gold)

```text
Fast-F1 API (2018-2026 + Live 2027)          External Metadata
   │                                            │ (Circuit Archetypes, Pirelli C1-C6,
   ▼                                            │  FIA Grid Penalties, Weather Forecast)
[Bronze] data/cache/ (Fast-F1 local cache)      │
   │                                            │
   ▼                                            ▼
[Silver] data/raw/*.parquet  <──────────────────┘
   - events.parquet
   - session_results.parquet
   - laps.parquet
   - weather.parquet
   │
   ▼
[Gold] data/processed/
   - latent_ratings.parquet (Output Bayesian State-Space)
   - features_cp0_preweekend.parquet
   - features_cp_sprint_pole.parquet
   - features_cp_sprint_win.parquet
   - features_cp_main_pole.parquet
   - features_cp_main_win.parquet
```

### Penanganan Limitasi Data Fast-F1 (Era 2026+)
- **Tersedia penuh:** Hasil sesi, grid, DNF status, lap time, sector time, speed trap, ban (kompon & umur), pit stop, track status, cuaca, serta telemetri dasar (speed, throttle, brake, RPM, gear, X/Y/Z).
- **Tidak tersedia di feed publik F1:** Status Active Aero (X/Z-mode), persentase baterai ERS/deployment kW, fuel load, setup mobil.
- **Mitigasi via Derived Features (terinspirasi TracingInsights):**
  - *Fuel-corrected lap time* (mengoreksi pengurangan berat bahan bakar sepanjang stint).
  - *Straight-line vs Cornering speed ratio* (proxy efisiensi aero & deployment hybrid).
  - *Green-flag pace cleaning* (membuang in/out lap, lap SC/VSC/Yellow Flag, dan lap terhalang traffic).

---

## 4. Feature Engineering & Strategi Mengatasi Reset Regulasi (2026 & 2027)

### 4.1 Pemisahan Sinyal Regime-Dependent vs Regime-Invariant
1. **Dynamic Bayesian State-Space Ratings (Driver vs Constructor):**
   - Setiap akhir pekan, performa relatif pembalap $i$ di tim $c$ dimodelkan sebagai:
     $$y_{i,c,t} = \theta^{\text{driver}}_{i,t} + \theta^{\text{car}}_{c,t} + \epsilon_{i,c,t}$$
   - Dipisahkan untuk **Quali Pace** dan **Race Pace**.
   - **Regime-Reset Mechanism (2-Tier):** Saat memasuki musim *Major Reset* (`2022`, `2026`), prior $\theta^{\text{car}}_{c,t}$ di-*shrink* kuat menuju mean ($\gamma_{\text{car}} \approx 0.35\text{–}0.45$) dan variansnya ($\sigma^2_{\text{car}}$) diperbesar drastis. Saat memasuki *Moderate Powertrain/Energy-Split Reset* (`2027`: ICE +5% ke 3150 MJ/h, boost 5.0 barA, MGU-K tiered 300/250/350 kW, ES 4.5 MJ, ADUO), diterapkan shrinkage moderat ($\gamma_{\text{car}} \approx 0.65\text{–}0.75$) dengan inflasi varians menengah (detail di `docs/2027_regulations_impact.md`). Sementara $\theta^{\text{driver}}_{i,t}$ memiliki *decay* kecil karena skill pembalap (diukur relatif terhadap rekan setim) tetap terbawa lintas era.
   - **Robust Update (Anti-Noise Chaos):** Pembaruan rating menggunakan *clean green-flag pace* dan *qualifying pace* (bukan posisi finis mentah semata) dengan *clipped / Student-t robust residual* agar balapan kacau akibat crash, hujan mendadak, atau strategi SC tidak merusak estimasi kekuatan mobil/pembalap.
   - **Efek di awal 2027:** Saat $\sigma_{\text{car}}$ tinggi di Round 1–3, model otomatis menurunkan bobot prior mobil 2026 dan memperbesar bobot sinyal FP/Quali akhir pekan 2027, lalu mengonvergensi cepat ke peta kekuatan baru 2027.

2. **Within-Session Relative Normalization (Scale-Invariant):**
   - Tidak menggunakan waktu lap mentah (misal `1:18.420`) karena kecepatan mobil berubah drastis antar regulasi.
   - Semua fitur pace menggunakan `% gap to session fastest`, `z-score within session`, dan `delta to teammate`.

3. **Domain Features Utama:**
   - **Prior & Form:** $\mu_{\text{driver}}, \sigma_{\text{driver}}, \mu_{\text{car}}, \sigma_{\text{car}}$, EWMA finish/quali position (3 & 5 race), histori pembalap & tim di sirkuit tersebut.
   - **Practice Signals:** Short-run best lap gap, long-run fuel-corrected median gap, tyre degradation slope (detik/lap), speed trap rank, lap count.
   - **Qualifying Signals (khusus target Race/Sprint Win):** Grid position aktual (post-penalty), gap Q3/SQ3 ke Pole, selisih vs rekan setim, serta interaksi `grid_position × circuit_overtaking_difficulty`.
   - **Reliability & Aleatoric Risk:** Rolling mechanical DNF rate (tim/PU) & crash/incident DNF rate (pembalap) yang distabilkan dengan **Empirical Bayes shrinkage** menuju rata-rata grid (mencegah lonjakan ekstrem akibat sampel kecil), ditambah **historical Safety Car / VSC rate per sirkuit**.
   - **Track & Weather:** Tipe sirkuit (street vs permanent), *downforce/power profile*, probabilitas hujan, suhu aspal, serta *wet-weather driver skill*.

---

## 5. Analisis Algoritma: Plus, Minus, dan Alasan Pemilihan

Proyek ini menggunakan **progresi 4 tingkat algoritma** dari baseline sederhana hingga SOTA agar setiap peningkatan performa dapat dibuktikan secara ilmiah (ablation study).

### 5.1 Ringkasan Perbandingan Algoritma

| Algoritma | Peran di Pipeline | Kelebihan Utama | Kekurangan / Risiko | Alasan Dipilih |
| :--- | :--- | :--- | :--- | :--- |
| **1. Plackett-Luce / Multinomial Logistic (Linear Listwise)** | **Strong Baseline** | Sangat cepat, probabilitas otomatis valid ($\sum p = 1$), sangat transparan, anti-overfitting pada dataset kecil. | Hanya menangkap hubungan linear; tidak bisa menangkap interaksi kompleks (misal *grid × hujan × karakter sirkuit*). | Menjadi tolok ukur ilmiah yang adil. Model kompleks wajib mengalahkan baseline ini di Log-Loss & Brier Score. |
| **2. Dynamic Bayesian State-Space (Kalman / Hierarchical Rating)** | **Latent Feature Engine (Backbone)** | Secara matematis memisahkan *skill pembalap* vs *kecepatan mobil*; menghasilkan **ketidakpastian ($\sigma$)**; sangat elegan untuk menangani **reset regulasi 2022/2026/2027** via *variance inflation*. | Sensitif terhadap pemilihan hyperparameter *process noise* & *reset shrinkage*; butuh validasi hati-hati agar tidak *over-react* ke satu balapan aneh (hujan/crash). | Solusi paling teruji di riset *sports analytics* (F1, catur, sepak bola) untuk mengatasi *concept drift* dan perpindahan pembalap antar tim. |
| **3. Listwise GBDT (LightGBM / CatBoost + Softmax & Temperature Scaling)** | **Main SOTA Tabular Model** | SOTA untuk data tabular; otomatis menangkap interaksi non-linear (*grid × overtaking difficulty × cuaca*); toleran terhadap fitur hilang (seperti FP2/FP3 di Sprint Weekend); sangat kompatibel dengan **SHAP**. | Secara default tidak melihat pembanding antar-baris secara langsung kecuali diformulasikan dengan *listwise ranking/softmax loss* atau fitur relatif; bisa kurang terkalibrasi tanpa *Temperature Scaling*. | Kombinasi terbaik antara akurasi, stabilitas pada ukuran data F1 (~180 balapan sejak 2018), kecepatan training, dan interpretabilitas portfolio. |
| **4. Neural Set-Ranker (PyTorch Self-Attention / Set Transformer)** | **SOTA+ Deep Learning Challenger** | Secara native memproses **seluruh $N$ pembalap di grid sekaligus** (20 mobil di 2018–2025, **22 mobil** di 2026–2027 via dynamic masking) dalam satu sesi via *Self-Attention*; langsung mengoptimalkan *Multi-class Cross-Entropy (Log-Loss)* per sesi. | Butuh regularisasi ketat (*dropout*, *weight decay*, dimensi kecil) karena jumlah balapan F1 relatif terbatas (~150–200 race sejak 2018); lebih sensitif terhadap scaling/missing value & lebih sulit diinterpretasi. | Menunjukkan penguasaan arsitektur modern (*Set-based Deep Learning / Listwise Attention*) untuk portfolio, dan ideal digabungkan (*ensemble*) dengan GBDT. |
| **5. DNF-Adjusted Probability / Monte Carlo Post-Processing** | **Calibration & Simulation Layer (khusus Race)** | Memodelkan realitas F1 bahwa mobil tercepat pun bisa kalah karena DNF mekanis/insiden atau Safety Car; meningkatkan kualitas kalibrasi probabilitas ekstrem (mencegah overconfidence 95%). | Estimasi probabilitas DNF/SC punya *noise* tinggi karena kejadiannya jarang (*rare event*). | Memberi sentuhan *probabilistic modeling* yang realistis dan berdampak langsung pada perbaikan Log-Loss di Main Race. |

### 5.2 Catatan Penting: Ukuran Data, Aleatoric Uncertainty, & Guardrail Produksi
- **Aleatoric vs Epistemic Uncertainty:** Kejadian tak terduga saat balapan (baut roda macet, tabrakan lap 1, hujan mendadak, SC) adalah *aleatoric uncertainty* (*irreducible noise*). Tujuan model bukan tebakan deterministik 100%, melainkan **probabilitas terkalibrasi** yang secara realistis menyerap risiko sirkuit (SC rate, cuaca, DNF) dan mengalahkan baseline kuat di *Log-Loss*.
- **Skala Data & Anti-Overfitting (~190–200 balapan sejak 2018):**
  - **Listwise GBDT + Bayesian Latent Features** menjadi tulang punggung utama yang paling stabil pada ~3.800–4.000 baris pembalap-balapan.
  - **Neural Set-Ranker** dirancang **ringkas (*lightweight*)** (1–2 layer Self-Attention, `d_model=32/64`, dropout kuat) dan **wajib lulus ablation study** pada validasi kronologis 2022 & 2026. Model/ensemble hanya dipromosikan ke produksi 2027 jika terbukti menurunkan Log-Loss secara konsisten dibanding model yang lebih sederhana.

---

## 6. Protokol Validasi & Evaluasi (Strict Anti-Leakage)

1. **Expanding Window Temporal Cross-Validation:**
   - **Tidak ada random split.** Model untuk memprediksi Round $r$ di musim $Y$ hanya boleh dilatih pada data sebelum Round $r$ (termasuk *scaler*, *Bayesian state*, dan *temperature scaling* di-fit ketat hanya pada data masa lalu).
2. **Regime-Shift Stress Tests (Simulasi 2027):**
   - **Stress Test 1 (Era 2022):** Latih `2018–2021`, uji rolling sepanjang `2022`.
   - **Stress Test 2 (Era 2026 — Simulasi Langsung untuk 2027):** Latih `2018–2025`, uji rolling balapan demi balapan sepanjang `2026` (mengukur seberapa cepat model beradaptasi di Round 1–5 vs Round 6–24).
3. **Metrik Evaluasi:**
   - **Primary:** Multi-class **Log-Loss (Cross-Entropy)** per sesi & **Brier Score** (mengukur ketepatan probabilitas).
   - **Calibration:** **Expected Calibration Error (ECE)** & *Reliability Diagram*.
   - **Ranking/Decision:** **Top-1 Accuracy**, **Top-3 Accuracy (Podium/Front-Row coverage)**, dan **MRR (Mean Reciprocal Rank)**.
   - **Value of Information:** Perbandingan Log-Loss antar-checkpoint (`Pre-Weekend` vs `Post-FP` vs `Post-Quali`).
   - **Explainability:** **SHAP values** lokal per balapan (menjelaskan faktor penentu kandidat pemenang).

---

## 7. Roadmap Implementasi Bertahap

### Phase 0: Setup & Verifikasi Environment *(Selesai)*
- Struktur folder modular, `.venv` terisolasi (Python 3.15), `fastf1 3.10.0`, `lightgbm`, `scikit-learn`, `pandas`, `pyarrow`.

### Phase 1: Data Ingestion Pipeline & EDA (2018–2026)
- **Modul:** `src/f1_predictor/data/ingest.py`, `src/f1_predictor/data/schema.py`
- **Deliverable:**
  - Skrip ingestion tahan-error dengan caching Fast-F1 & retry untuk mengekstrak `events`, `session_results`, `laps`, `weather` ke Parquet (`data/raw/`).
  - Tabel metadata eksternal (`data/external/circuits.csv`, `pirelli_compounds.csv`).
  - Notebook EDA (`notebooks/01_eda_2018_2026.ipynb`) untuk memverifikasi integritas data, format Sprint Weekend, pola korelasi Grid→Win & FP→Pole, serta anomali musim 2026.

### Phase 2: Dynamic Bayesian State-Space Engine & Anti-Leakage Feature Store
- **Modul:** `src/f1_predictor/features/bayesian_ratings.py`, `src/f1_predictor/features/session_pace.py`, `src/f1_predictor/features/build_dataset.py`
- **Deliverable:**
  - Mesin rating Driver vs Constructor dengan mekanisme *regime-reset* (2022, 2026, 2027) + visualisasi trajektori rating tim & pembalap.
  - Generator dataset terpisah per checkpoint (`CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, `CP-R`) lengkap dengan unit test anti-leakage di `tests/test_no_leakage.py`.

### Phase 3: Strong Baselines & Listwise GBDT + Calibration
- **Modul:** `src/f1_predictor/models/baselines.py`, `src/f1_predictor/models/listwise_gbdt.py`, `src/f1_predictor/models/calibration.py`, `src/f1_predictor/evaluation/backtest.py`
- **Deliverable:**
  - Benchmark Baseline (Heuristic + Plackett-Luce Logistic) vs Listwise LightGBM/CatBoost.
  - Optimasi *Temperature Scaling* & DNF probability adjustment.
  - Laporan backtest kronologis lengkap (khususnya performa adaptasi di musim 2022 & 2026) + analisis SHAP.

### Phase 4: SOTA+ Neural Set-Ranker (PyTorch) & Ensembling
- **Modul:** `src/f1_predictor/models/set_ranker.py`, `src/f1_predictor/models/ensemble.py`
- **Deliverable:**
  - Implementasi *lightweight Self-Attention Set-Ranker* yang memproses 20 pembalap sekaligus per sesi.
  - Ablation study: apakah ensemble `GBDT + Neural Set-Ranker` secara konsisten menurunkan Log-Loss dibanding model tunggal.

### Phase 5: Live 2027 Inference CLI & Portfolio Presentation
- **Modul:** `src/f1_predictor/predict_2027.py` (+ opsional dashboard Streamlit)
- **Deliverable:**
  - Command-line / script mingguan untuk musim 2027: `ingest sesi terbaru → update Bayesian state → output tabel probabilitas pemenang & top-3 + plot SHAP`.
  - Dokumentasi portfolio akhir yang rapi di `README.md` dan `reports/figures/`.
