# F1 Race & Pole Position Predictor (2027 Live System)

[![Python 3.15](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
![Tests](https://img.shields.io/badge/pytest-60%2F60%20passing-16A34A)

Sistem prediksi probabilistik Formula 1 untuk musim 2027 dengan empat target utama (Sprint Pole, Sprint Winner, Main Pole, Main Race Winner) pada lima checkpoint kausal (`CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, `CP-R`). Pipeline ini dibuat untuk engineer atau analis balap yang butuh estimasi probabilitas grid terkalibrasi, rencana strategi pit stop, dan proyeksi waktu lap kualifikasi tanpa kebocoran data masa depan.

Di balik layar, prediksi menggabungkan rating Kalman Bayesian dengan 2-tier regulation reset (`2022`, `2026`, `2027`), empat famili model listwise ML, dan simulator strategi balapan Monte Carlo.

## Quick Start & Rutinitas CLI (`.\f1`)

### Setup Environment (Windows PowerShell)
```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip install --no-deps -e .
```

### Rutinitas Mingguan Musim 2027

| Waktu | Tujuan | Command |
| :--- | :--- | :--- |
| Kamis (sebelum FP1 seri ke-`r`) | Prediksi pre-weekend (`CP-0` Pole & Win; update lineup di `data/external/lineup_2027.csv` bila ada perubahan) | `.\f1 pre 1` (atau `.\f1 pre 6 monaco`) |
| Jumat (setelah FP1 / FP2) | Tarik telemetri FP terbaru, update fitur checkpoint, lalu prediksi Sprint Pole (`CP-S1`) atau Main Pole (`CP-Q`) | `.\f1 live 1` |
| Sabtu (setelah SQ / FP3 / Quali) | Tarik hasil kualifikasi terbaru lalu prediksi Sprint Win (`CP-S2`) atau Main Race Winner (`CP-R`) | `.\f1 live 1` |
| Senin (setelah race selesai) | Tarik hasil race terakhir, update Bayesian ratings, dan fast retrain seluruh model (~25 detik) | `.\f1 retrain 2027` |
| Jumat / Sabtu seri berikutnya (`r+1`) | Tarik sesi terbaru seri berikutnya dan jalankan prediksi memakai model terbaru | `.\f1 live 2` |

Kalau lupa menjalankan `.\f1 retrain 2027` di hari Senin, tambahkan flag `-r` saat memanggil prediksi seri berikutnya (`.\f1 live 2 -r`). Flag ini menarik sesi selesai sebelumnya, menjalankan retrain kausal, lalu langsung memprediksi seri ke-2.

### Command Tambahan (Strategi, Replay, What-If)
```powershell
# Briefing strategi pit stop, pilihan ban, race pace per lap, dan proyeksi waktu kualifikasi
.\f1 strategy 2026 2
.\f1 strategy 2027 1 australia

# Replay 1 balapan historis atau seluruh 6 checkpoint Sprint Weekend
.\f1 replay 2026 2
.\f1 replay 2026 2 all

# Simulasi What-If: penalti grid Power Unit (-p) dan prakiraan hujan (-w)
.\f1 replay 2026 1 -p RUS:+10 -w
.\f1 live 1 -p VER:+5 -w

# Lihat daftar kode sirkuit singkat untuk `.\f1 pre` dan `.\f1 strategy`
.\f1 circuits
```

Wrapper `.\f1 ...` otomatis memanggil interpreter `.venv` tanpa perlu aktivasi manual. Jika `.venv` sudah aktif di terminal, perintah bisa disingkat menjadi `f1 pre 1`, `f1 live 1`, `f1 strategy 2026 2`, atau `f1 retrain 2027`.

### Output Prediksi & Format `report.pdf`
Setiap kali prediksi dijalankan, seluruh file keluaran disimpan per musim, ronde, dan sesi di `reports/predictions/<season>/R<round>_<Event>/<Session>/` (contoh: `reports/predictions/2027/R01_Australian_Grand_Prix/CP-0_Main_Race_Winner/`):

- `prediction_card.png`: Top-10 contenders, konsensus antar-model, dan local exact TreeSHAP dengan nama fitur formal serta keterangan singkatan.
- `race_card.md`: ringkasan briefing balapan berbahasa Inggris, termasuk tabel strategi atau proyeksi lap time kualifikasi.
- `predictions.csv` dan `predictions.json`: probabilitas seluruh 22 mobil, implied fair odds, rencana pit stop, dan proyeksi waktu kualifikasi.
- `report.pdf`: dossier cetak A4 berbahasa Inggris berbasis HTML5+SVG dengan layout berbeda sesuai jenis sesi:

| Jenis Sesi | Halaman | Isi Utama `report.pdf` |
| :--- | :---: | :--- |
| Qualifying (`CP-0` / `CP-S1` / `CP-Q`) | 4 | Briefing Pole, klasemen 22 mobil + proyeksi lap time, peta cut-off Q1/Q2/Q3 & duel rekan setim, SHAP + glosarium |
| Main Race (`CP-0` / `CP-R`) | 5 | Briefing balapan, klasemen 22 mobil + Podium %, strategi pit stop Pirelli & sisa ban, telemetri race pace per lap & gap kumulatif, SHAP + glosarium |
| Sprint Race (`CP-S2`) | 4 | Briefing 100 km, klasemen 22 mobil, kurva crossover Soft vs Medium stint tunggal, SHAP + glosarium |

## Arsitektur & Metodologi

![F1 2027 End-to-End Computational Architecture](docs/assets/system_architecture.png)

File vektor tersedia di [`docs/assets/system_architecture.svg`](docs/assets/system_architecture.svg) dan file sumber VectorCraft di [`docs/assets/system_architecture.vectorcraft`](docs/assets/system_architecture.vectorcraft).

Alur sistem bergerak dari kiri ke kanan: telemetri eksternal masuk ke data pipeline untuk menghasilkan Silver Parquet, rating Kalman Bayesian, dan Gold Causal Checkpoints. Lima famili model (empat model listwise ML ditambah simulator fisika/Monte Carlo) menghasilkan skor per sesi yang dievaluasi lewat expanding-window OOF, dikalibrasi, lalu digabung di Log-Opinion Pool menjadi production model bundle (`sprint4_production_bundle.pkl`). Saat pekan balapan berjalan, Inference Gateway memuat bundle ini untuk simulasi What-If dan rendering PDF, sementara siklus Monday Weekly Retrain mengembalikan hasil balapan terbaru ke Kalman dan training ulang ensemble.

Empat target prediksi dipetakan ke lima checkpoint kausal: Sprint Pole (`CP-S1`, post-FP1 khusus Sprint Weekend), Sprint Winner (`CP-S2`, post-Sprint Qualifying dengan Pooled Main+Sprint Transfer), Main Pole (`CP-0` pre-weekend dan `CP-Q` pre-qualifying), serta Main Race Winner (`CP-0` pre-weekend dan `CP-R` pre-race dengan 5-Model Strategy-Integrated Ensemble).

### Data Ingestion & Silver Store (`src/f1_predictor/data/`)
Penarikan telemetri utama memakai Fast-F1 dengan cache lokal (`data/cache/`), dibantu fallback OpenF1 / Ergast (`openf1_fallback.py`) untuk melengkapi musim `2018-2021` dan menutup celah feed live. Data eksternal disimpan di `data/external/circuits.csv` (37 sirkuit: tipe jalan raya/permanen, profil aero/power, skor kesulitan menyalip 1-5, panjang lap) dan `data/external/lineup_2027.csv` (22 mobil / 11 tim).

Modul `schema.py` dan `ingest.py` menormalisasi variasi nama sesi historis (termasuk `Sprint Shootout` / `SS` 2023 dan `Sprint Qualifying` 2021-2022) ke tujuh kode kanonis: `FP1`, `FP2`, `FP3`, `SQ`, `S`, `Q`, `R`. Setiap tabel divalidasi dengan skema PyArrow, dideduplikasi pada primary key, dan ditulis dengan incremental upsert agar aman dari rate limit mingguan.

Korpus Silver `2018-2026` di `data/raw/` memuat empat tabel:

| Tabel | Jumlah Baris | Cakupan Utama |
| :--- | :---: | :--- |
| `events` | 174 | Jadwal seri Grand Prix `2018-2026` |
| `session_results` | 13,256 | Klasifikasi, posisi grid, Q1/Q2/Q3, status DNF/DSQ |
| `laps` | 315,729 | Waktu sektor, speed trap, kompon ban, nomor stint, usia ban, `is_pit_in_lap`, `is_pit_out_lap`, `track_status` |
| `weather` | 57,092 | Suhu aspal, suhu udara, curah hujan |

### Dynamic Bayesian State-Space Ratings (`features/bayesian_ratings.py`)
Untuk memisahkan skill pembalap dari kecepatan mobil konstruktor tanpa melihat hasil ronde berjalan, setiap observasi pace kualifikasi dan balapan dimodelkan dengan Joint Linear-Gaussian Kalman Filter yang menyimpan full driver-car cross-covariance:

$$y_{i,c,t} = \theta_{\text{driver}}[i, t] + \theta_{\text{car}}[c, t] + \varepsilon_{i,c,t}$$

Nilai $y_{i,c,t}$ menyatakan selisih pace dalam sesi relatif terhadap median grid dalam persen (positif berarti lebih cepat dari median). Filter selalu mengeluarkan prior $(\mu_{t|t-1}, \sigma_{t|t-1})$ sebelum membaca sesi apa pun di ronde ke-$t$.

State mobil berlanjut mengikuti constructor lineage lintas rebranding komersial (misalnya `Renault -> Alpine` dan `Sauber -> Alfa Romeo -> Kick Sauber -> Audi`), sedangkan entri baru seperti `Cadillac (2026)` dimulai dengan ketidakpastian prior tinggi ($\sigma_{\text{car}} = 1.10$). Transisi antarmusim diatur lewat `RegimeResetConfig`:
- Musim normal: peluruhan mobil $\gamma_{\text{car}} = 0.85$ dengan process noise $\sigma = 0.35$ (skill pembalap $\gamma_{\text{drv}} = 0.96, \sigma = 0.09$).
- Major Reset (`2022`, `2026`): penyusutan performa mobil $\gamma_{\text{car}} = 0.40$ dan noise $\sigma = 0.90$ untuk perombakan sasis/regulasi total.
- Moderate Powertrain/Energy-Split Reset (`2027`): $\gamma_{\text{car}} = 0.70$ dan noise $\sigma = 0.55$, dikalibrasi terhadap regulasi FIA 2027 (`docs/2027_regulations_impact.md`: ICE fuel flow $+5\%$ ke `3,150 MJ/h`, batas turbo `5.0 barA`, MGU-K `300/250/350 kW`, ES `4.5 MJ`, dan mekanisme ADUO).

Sebagai outlier guardrail, residual di atas ambang Huber (`0.90%`) atau observasi dari sesi basah (`2.0x` varians), proxy (`1.8x`), dan Sprint (`1.6x`) otomatis diberi varians observasi lebih besar supaya insiden acak tidak merusak estimasi pace kering.

### Gold Causal Feature Store (`features/build_dataset.py`, `session_pace.py`)
Setiap tabel checkpoint hanya mengambil data sesi yang sudah selesai sebelum target diprediksi, dan aturan ini dicek otomatis oleh `tests/test_no_leakage.py`:

| Checkpoint | File Gold Parquet (`data/processed/`) | Baris | Kolom | Ronde | Sinyal Utama yang Diizinkan |
| :--- | :--- | :---: | :---: | :---: | :--- |
| `CP-0` | `features_cp0_preweekend.parquet` | 3,165 | 67 | 156 | Prior Kalman Bayesian, EWMA 3/5 seri, EB Circuit Affinity, DNF/SC historis (0 lap latihan) |
| `CP-S1` | `features_cp_sprint_pole.parquet` | 492 | 64 | 24 | `CP-0` + FP1 Quali-Sim, speed-trap Z-score, suhu aspal |
| `CP-S2` | `features_cp_sprint_win.parquet` | 551 | 71 | 27 | `CP-S1` + Sprint Grid (SQ), gap SQ ke pole, FP1 Long-Run Pace |
| `CP-Q` | `features_cp_main_pole.parquet` | 3,103 | 66 | 153 | `CP-0` + telemetri `FP1-FP3` (atau `FP1+SQ+S`), fuel-corrected pace, flag Rookie FP1 |
| `CP-R` | `features_cp_main_win.parquet` | 3,103 | 73 | 153 | `CP-Q` + Main Grid, gap kualifikasi, penalti grid, interaksi `Grid x Overtaking x Wet` |

### Lima Famili Model Listwise & Strategy Engine (`models/`, `strategy/`)
Setiap famili model memprediksi skor listwise satu grid penuh dengan ukuran variabel $N_g \in [18, 24]$, lalu menormalisasinya lewat Group Softmax sehingga $\sum_{i=1}^{N_g} p_{g,i} = 1$:

1. **Heuristic Listwise (`baselines.py`)**: baseline deterministik berdasar prior Bayesian, posisi grid, dan sinyal FP. Tanpa parameter terlatih, model ini menjaga stabilitas prediksi di seri-seri awal setelah reset regulasi.
2. **Plackett-Luce Conditional Logit (`baselines.py`)**: model parametrik linear dengan listwise negative log-likelihood dan regularisasi L2 (`l2_penalty = 1.5`).
3. **Listwise Softmax LightGBM (`listwise_gbdt.py`)**: GBDT dengan custom objective per sesi (`grad = p - y`, `hess = max(p(1-p), 1e-6)`) dan fitur relatif `__rel_to_best` terhadap pembalap tercepat di sesi yang sama. Hyperparameter dikunci ringan untuk skala sampel F1 (`max_depth = 3`, `num_leaves = 7`, `min_child_samples = 30`, `reg_alpha = 1.2`, `reg_lambda = 6.0`, `lr = 0.035`), memakai chronological early stopping (`35` ronde) dan Native TreeSHAP (`pred_contrib = True`).
4. **Permutation-Equivariant Self-Attention Neural Set-Ranker (`set_ranker.py`)**: memproses seluruh matriks grid $X_g \in \mathbb{R}^{N_g \times D}$ sekaligus lewat scaled dot-product cross-driver attention tanpa positional encoding sehingga keluaran 100% permutation-equivariant:
   $$H_0 = \text{GELU}(\text{LN}(X_g W_{\text{in}} + b_{\text{in}})), \quad A = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right), \quad s_g = \text{LN}(H_0 + (A V) W_o) w_{\text{head}} + X_g w_{\text{skip}}$$
   Konfigurasi menggunakan `d_model = 24`, AdamW `lr = 0.012`, `weight_decay = 0.08`, `skip_l2 = 0.60`, dan `dropout = 0.15`. Implementasinya menyediakan dua backend (PyTorch dan vectorized pure-NumPy analytical backpropagation) dengan akurasi gradien terhadap finite differences `< 1e-5` dan error permutation equivariance `< 1e-11`.
5. **Physics & Monte Carlo Race Strategy Engine (`strategy/`)**: terdiri dari tiga komponen yang berjalan berurutan:
   - `tyre_pace.py` mengestimasi pit lane loss kausal, selisih kecepatan kru pit tiap tim, kurva degradasi `SOFT`/`MEDIUM`/`HARD` terkoreksi fuel burn dan suhu aspal, serta sisa set ban baru (`H·M·S`) dari sesi pra-balapan.
   - `quali_time.py` memproyeksikan waktu lap kualifikasi (`M:SS.mmm`) beserta rentang P10-P90 berdasarkan track evolution FP ke Q dan patokan sirkuit historis, dengan median error pole `0.618 detik` pada `N = 137` sesi `2022-2026`.
   - `simulator.py` mengoptimasi strategi kering legal FIA (minimal 2 kompon berbeda: `1-Stop` vs `2-Stop`, penentuan pit window pada crossover degradasi dengan median error pit pertama `4.0 lap`), lalu menjalankan simulasi Monte Carlo `1,200` iterasi (variasi start Lap 1, dirty air sesuai skor menyalip sirkuit, risiko slow pit stop, kompresi Safety Car/VSC, dan DNF) untuk menghasilkan `prob_strategy_sim`.

Karena sampel Sprint terbatas (`N = 18` pada `2024-2026`), `pooled_sprint.py` melatih model ML `CP-S1` dan `CP-S2` dengan Pooled Main + Sprint Transfer Learning (`sprint_weight = 2.0`, `main_weight = 1.0`, indikator `is_sprint_session`) sambil membuang sesi Main pada akhir pekan yang sama supaya tetap kausal.

### Evaluasi Kausal, Kalibrasi OOF & Log-Opinion Pool (`evaluation/`, `calibration.py`, `ensemble.py`)
Validasi berjalan pada expanding-window kronologis `2022 R01 -> 2026 R23` (`115` balapan utama dan `18` sprint) di `evaluation/backtest.py`. Pada setiap ronde uji, sistem melatih ulang rating, preprocessor, model, kalibrator, dan bobot ensemble hanya dari ronde sebelumnya.

Tahap post-processing di `calibration.py` menerapkan Softmax Temperature Scaling (`L-BFGS-B` pada logit OOF historis) lalu DNF Survival Redistribution & Safety-Car Aleatoric Floor (kembali ke identitas bila tidak menurunkan OOF Log-Loss). Probabilitas terkalibrasi dari tiap famili model kemudian digabung lewat Causal Log-Opinion Pool di `ensemble.py` dengan regularisasi bobot simpleks (`weight_shrinkage_l2 = 0.08`):

$$z_{\text{ens}}(g, i) = \frac{1}{T} \sum_{m=1}^{M} w_m \log\!\left(\text{clip}(p_m(g, i), 10^{-6}, 1)\right), \quad p_{\text{ens}}(g) = \text{softmax}(z_{\text{ens}}(g))$$

Ensemble hanya menggantikan model tunggal terbaik apabila menurunkan OOF Log-Loss. Seluruh 6/6 checkpoint lolos promotion guardrail. Di `CP-R_main_win`, masuknya `Strategy-MonteCarlo` (bobot `16.2%`, `T = 0.8622`) menurunkan OOF Log-Loss dari `1.2140` ke `1.1878` (`-0.0262` keseluruhan, `-0.1042` pada 49 balapan upset non-pole, dan `-0.0278` pada musim regulasi baru 2026).

## Hasil Benchmark & Ablation

Seluruh metrik di bawah dihitung out-of-fold pada `2022-2026` (`115` balapan utama dan `18` sprint `2024-2026`). Sebagai pembanding, uniform random baseline memiliki `LL = 2.9957` (20 mobil) dan `3.0910` (22 mobil).

| Task / Checkpoint | `N` | Best Single Model (LL) | Causal-Ensemble LL | Ensemble Brier / ECE | Top-1 / Top-3 | Guardrail Decision |
| :--- | :---: | :--- | :---: | :---: | :---: | :--- |
| `CP-0` Main Pole | 115 | Plackett-Luce (`1.7705`) | **`1.7569`** (`+0.0135`) | `0.7642 / 0.0062` | `35.7% / 79.1%` | `PROMOTE_ENSEMBLE` |
| `CP-Q` Main Pole | 115 | Listwise-LGBM (`1.6790`) | **`1.6387`** (`+0.0402`) | `0.7154 / 0.0033` | `43.5% / 78.3%` | `PROMOTE_ENSEMBLE` |
| `CP-0` Main Win | 115 | Heuristic (`1.5295`) | **`1.5211`** (`+0.0084`) | `0.6928 / 0.0067` | `46.1% / 80.9%` | `PROMOTE_ENSEMBLE` |
| `CP-R` Main Win | 115 | Listwise-LGBM (`1.2157`) | **`1.1878`** (`+0.0279`*, 5-Model+Strategy) | **`0.5655 / 0.0094`** | `53.0% / 93.0%` | `PROMOTE_5MODEL_ENSEMBLE` |
| `CP-S1` Sprint Pole* | 18 | Heuristic (`1.8871`) | **`1.8840`** (`+0.0032`) | `0.8002 / 0.0129` | `27.8% / 72.2%` | `PROMOTE_ENSEMBLE` |
| `CP-S2` Sprint Win* | 18 | Heuristic (`0.9932`) | **`0.9894`** (`+0.0038`) | **`0.4923 / 0.0189`** | **`72.2% / 94.4%`** | `PROMOTE_ENSEMBLE` |

*\*Pooled Main + Sprint Transfer Learning menurunkan Log-Loss `Listwise-LGBM` sebesar `-0.257` di `CP-S1` dan `-0.230` di `CP-S2`. Pada `CP-R` Main Win, tambahan `Strategy-MonteCarlo` (bobot `16.2%`, `T = 0.8622`) memotong Log-Loss OOF dari `1.2140` ke `1.1878`.*

Pada stress test musim regulasi baru `2026` (22 mobil, `N = 23` pada `CP-R` Main Win), 5-Model Strategy-Integrated Ensemble mencatat `Log-Loss = 1.1116`, `Brier = 0.5132`, dan `Top-3 = 95.7%` (`22/23`), lebih baik dibanding 4-Model Ensemble (`LL = 1.1394`, `Brier = 0.5204`).

Pada ablation study `CP-Q`, menghapus FP Telemetry memperburuk `2026 R1-R5` sebesar `+0.4790`; menghapus 2-Tier Regime-Reset Inflation memperburuk `+0.1850` (`2026 R1-5`) dan `+0.3324` (`2022 R1-5`); menghapus Bayesian State-Space Ratings memperburuk `+1.1101` (`2022 R1-5`).

![Master Benchmark & Promotion Guardrail](reports/notebook_outputs/04_neural_ensemble_ablation/03_full_model_family_benchmark.png)

## Notebooks, Pipeline Manual & Testing

Lima notebook eksplorasi, validasi, eksperimen, dan demo live menyimpan seluruh grafik (`.png`) serta tabel (`.csv`) di `reports/notebook_outputs/`:

| Notebook | Cakupan | Folder Output |
| :--- | :--- | :--- |
| [`01_eda_data_audit.ipynb`](notebooks/01_eda_data_audit.ipynb) | Multi-Season EDA (`2018-2026`, 156 GP), Grid->Win, DNF/Wet, telemetri 2026 | `reports/notebook_outputs/01_eda/` |
| [`02_bayesian_ratings_validation.ipynb`](notebooks/02_bayesian_ratings_validation.ipynb) | Kalman Driver vs Car disentanglement, 2-Tier Reset, proyeksi 2027 R1, anti-leakage | `reports/notebook_outputs/02_bayesian_features/` |
| [`03_modeling_backtest_shap.ipynb`](notebooks/03_modeling_backtest_shap.ipynb) | Baselines vs Listwise-LGBM, kalibrasi, error analysis 2026, exact TreeSHAP | `reports/notebook_outputs/03_modeling_backtest/` |
| [`04_neural_set_ranker_ensemble_ablation.ipynb`](notebooks/04_neural_set_ranker_ensemble_ablation.ipynb) | Neural Set-Ranker attention, Pooled Sprint Transfer, Causal Ensemble, ablation study | `reports/notebook_outputs/04_neural_ensemble_ablation/` |
| [`05_live_2027_inference_showcase.ipynb`](notebooks/05_live_2027_inference_showcase.ipynb) | Live Sprint replay, What-If grid penalty/wet simulator, 2027 R1 dry-run | `reports/notebook_outputs/05_live_2027_demo/` |

### Menjalankan Pipeline Manual & Test Suite
```powershell
# Re-ingest data historis atau tarik ronde baru manual
.\.venv\Scripts\python.exe -m f1_predictor.data.ingest --seasons 2026 --rounds 1 2

# Bangun ulang Bayesian Ratings & Gold Checkpoint Feature Store
.\.venv\Scripts\python.exe -m f1_predictor.features.build_dataset --start-season 2018 --end-season 2026

# Jalankan ulang backtesting, ensemble, ablation study, dan evaluasi strategi
.\.venv\Scripts\python.exe scripts/run_sprint3_backtest.py
.\.venv\Scripts\python.exe -u scripts/run_sprint4_experiments.py
.\.venv\Scripts\python.exe scripts/run_sprint6_strategy_eval.py

# Jalankan seluruh 60 unit, strategy, anti-leakage, gradient-check, dan CLI tests
.\.venv\Scripts\python.exe -m pytest -v
```

## Struktur Proyek
```text
├── f1.cmd                    # Wrapper CLI singkat (.\f1 pre / live / strategy / retrain / replay / circuits)
├── configs/                  # Konfigurasi musim, target, regime-reset, dan regulasi FIA 2027
├── data/
│   ├── cache/                # Cache lokal Fast-F1 & OpenF1 (diabaikan git)
│   ├── external/             # circuits.csv (37 sirkuit) & lineup_2027.csv (22 mobil / 11 tim)
│   ├── raw/                  # Silver Parquet per musim 2018-2026 (diabaikan git)
│   └── processed/            # Gold Feature Store & OOF predictions (diabaikan git)
├── docs/
│   ├── assets/               # Diagram arsitektur VectorCraft (system_architecture.png / .svg / .vectorcraft)
│   └── 2027_regulations_impact.md
├── models/                   # Bundle produksi terlatih & Bayesian state cache (diabaikan git)
├── notebooks/                # 5 notebook analisis & eksperimen (01-05)
├── reports/
│   ├── notebook_outputs/     # Grafik PNG & tabel CSV keluaran per notebook
│   ├── predictions/          # Output prediksi <musim>/R<ronde>_<Event>/<sesi>/ (PDF, PNG, MD, CSV, JSON)
│   └── sprint6_strategy_metrics.json
├── scripts/                  # Backfill, runner evaluasi/ablation/strategi, dan notebook executor
├── src/f1_predictor/         # Kode produksi (data, features, models, strategy, evaluation, cli, predict_2027, feature_labels, pdf_report, reporting)
└── tests/                    # 60 automated unit, strategy, anti-leakage, gradient-check, dan CLI tests
```
