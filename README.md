# F1 Race & Pole Position Predictor (2027 Live System)

[![Python 3.15](https://img.shields.io/badge/Python-3.15-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![Tests](https://img.shields.io/badge/pytest-60%2F60%20passing-16A34A)]()
[![Zero Leakage](https://img.shields.io/badge/Validation-Strict%20Causal%20Expanding%20Window-2563EB)]()
[![Grid Support](https://img.shields.io/badge/2027%20Grid-22%20Cars%20%2F%2011%20Teams-DC2626)]()

Sistem prediksi probabilistik **end-to-end** untuk Formula 1 musim **2027** berbasis **5-Family Listwise Ensembling** (*Heuristic*, *Plackett-Luce Conditional Logit*, *Listwise Softmax LightGBM*, *Permutation-Equivariant Self-Attention Neural Set-Ranker*, dan *Physics/Monte Carlo Race Strategy Simulator*), **Dynamic Bayesian State-Space Ratings** dengan mekanisme **2-Tier Regulation Reset (`2022`, `2026`, `2027`)**, serta arsitektur **Multi-Checkpoint** anti-*data leakage* (`CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, `CP-R`).

---

## 1. Arsitektur Komputasi & Alur Sistem End-to-End

Diagram berikut menggambarkan alur komputasi aktual sistem dari penarikan telemetri mentah hingga publikasi dossier PDF editorial dan siklus *closed-loop retrain* mingguan:

![F1 2027 End-to-End Computational Architecture](docs/assets/system_architecture.png)

*(Versi vektor skalabel tersedia di [`docs/assets/system_architecture.svg`](docs/assets/system_architecture.svg), dan file sumber asli VectorCraft di [`docs/assets/system_architecture.vectorcraft`](docs/assets/system_architecture.vectorcraft).)*

### Penjelasan Alur Diagram (Panduan Baca End-to-End)

Diagram di atas dibuat ringkas agar struktur sistem cepat terbaca; seluruh detail alur data, kode warna, dan perpindahan antar-komponen dijelaskan sebagai berikut:

**Legenda Domain & Konvensi Garis**
- **Hijau (*Data & Features*):** Penarikan telemetri, tabel *Silver Parquet*, metadata sirkuit & regulasi FIA 2027, serta *Gold Causal Checkpoints*.
- **Kuning (*Bayesian & ML*):** Estimasi *Joint Kalman State-Space*, empat famili model *listwise ML*, dan penggabungan probabilitas *Log-Opinion Pool*.
- **Ungu (*Strategy & Physics*):** Estimasi degradasi ban, proyeksi lap time kualifikasi, simulasi balapan *Monte Carlo*, serta komponen dossier strategi balapan utama.
- **Biru (*Calibration & Live 2027*):** Evaluasi *Causal Expanding-Window OOF*, kalibrasi suhu & *DNF survival*, perintah operasional CLI `.\f1`, renderer PDF, dan struktur ekspor.
- **Panah Hitam:** Aliran data maju (*forward data & inference flow*) dari sumber eksternal dan CLI melewati *Data Pipeline* / *Inference Gateway* menuju *Model Bundle* dan dossier akhir.
- **Panah Merah:** Jalur pelatihan, kalibrasi, aliran probabilitas model ke *Log-Opinion Pool*, serta bus umpan balik *Weekly Retrain* pascabalapan yang memicu pembaruan Kalman dan pelatihan ulang 5 famili model.
- **Ikon Silinder Hitam:** Penyimpanan lokal persisten di disk (prior Bayesian, cache simulasi strategi, metrik OOF, dan bundel produksi `sprint4_production_bundle.pkl`).

**Urutan Alur Komputasi Tahap demi Tahap**
1. **Input Eksternal & Operasional CLI (`External Feeds` & `2027 Live Ops -> Weekend CLI`):** Data telemetri diambil dari *Fast-F1* (dengan cadangan *OpenF1/Ergast*) bersama metadata sirkuit (`circuits.csv`) dan parameter regulasi FIA 2027 (`lineup_2027.csv`, `docs/2027_regulations_impact.md`). Saat pekan balapan berjalan, operator menjalankan perintah `.\f1` untuk mode *Pre-Weekend* atau *Live Sessions*.
2. **Pipa Data & Pembentukan Fitur Kausal (`Data Pipeline` -> `Bayesian State-Space` & `Causal Checkpoints`):** Data mentah dinormalisasi dan disimpan ke *Silver Lake* (`data/raw/`). Mesin `Bayesian State-Space` menjalankan *Joint Kalman* untuk memisahkan skill pembalap dari performa mobil serta menerapkan *2-Tier Reset* (`2022`, `2026`, `2027`). Hasil prior digabung dengan fitur sesi yang sah untuk membentuk lima *Causal Checkpoints* (`CP-0`, `CP-S1`, `CP-S2`, `CP-Q`, `CP-R`) di *Gold Store* (`data/processed/`).
3. **Pemodelan Paralel (`Listwise ML Models` & `Physics & Strategy`):** Setiap checkpoint dikirim ke **4 ML Families** (*Heuristic*, *Plackett-Luce*, *Listwise Softmax LightGBM*, dan *Self-Attention Neural Set-Ranker*). Secara paralel, modul **Physics & Strategy** menghitung kurva keausan ban & proyeksi waktu kualifikasi (`Tyre & Quali`), lalu menjalankan simulasi balapan **Monte Carlo** (`1,200` iterasi) untuk menghasilkan peluang strategi (`prob_strategy_sim`).
4. **Evaluasi & Kalibrasi Kausal (`Backtest & Calibration`):** Seluruh famili model diuji pada skema *Causal Expanding-Window OOF* (`2022 R01 -> 2026 R23`) lalu melewati *Temperature Scaling* dan *DNF Survival Redistribution* (`Temp & DNF`) agar probabilitas terkalibrasi baik dan tepat berjumlah `1.0000` per sesi.
5. **Agregasi & Penyimpanan Produksi (`Production Hub`):** Probabilitas terkalibrasi dari jalur ML dan strategi digabungkan dalam **Log-Opinion Pool** dengan bobot simpleks OOF optimal, lalu dibundel bersama *Causal Checkpoints* ke dalam **Model Bundle** (`sprint4_production_bundle.pkl`) dan disiapkan sebagai **2027 Exports**.
6. **Inferensi Live, Dossier PDF, & Siklus Mingguan (`Inference Gateway` -> `Dossiers` -> `Weekly Retrain`):** Saat pekan balapan, *Inference Gateway* memuat bundel model, menerapkan simulasi *What-If Overrides* (penalti grid `-p` atau lintasan basah `-w`), menjalankan *Strategy Runner*, dan merender tiga dossier PDF editorial khusus sesi (**Qualifying 4p**, **Main Race 5p**, **Sprint 4p**) lewat *PDF Renderer*. Setiap Senin setelah balapan usai, jalur merah **Weekly Retrain** (`.\f1 retrain 2027`) menarik hasil ronde terbaru secara inkremental, memperbarui state Kalman, dan melatih ulang seluruh ensemble (~25 detik) untuk menghadapi ronde berikutnya.

### Empat Target Prediksi & Lima Checkpoint Kausal
1. **Sprint Pole Position** (`CP-S1`: *Post-FP1*, khusus Sprint Weekend)
2. **Sprint Race Winner** (`CP-S2`: *Post-Sprint Qualifying*, memakai *Pooled Main+Sprint Transfer*)
3. **Main Pole Position** (`CP-0` Pre-Weekend & `CP-Q` Pre-Qualifying)
4. **Main Race Winner** (`CP-0` Pre-Weekend & `CP-R` Pre-Race, memakai **5-Model Strategy-Integrated Ensemble**)

---

## 2. Metodologi Teknis & Proses Pembuatan Model

Seluruh komponen berikut mencerminkan implementasi aktual pada kode sumber di `src/f1_predictor/` dan telah diverifikasi oleh *test suite* otomatis (`tests/`).

### Tahap 1: Data Ingestion & Silver Parquet Store (`src/f1_predictor/data/`)
- **Sumber Data:** Penarikan utama memakai **Fast-F1** dengan cache lokal wajib (`data/cache/`), dilengkapi *fallback* **OpenF1 / Ergast** (`openf1_fallback.py`) untuk melengkapi musim `2018-2021` dan kekosongan feed live. Metadata eksternal mencakup `data/external/circuits.csv` (37 sirkuit: tipe jalan raya/permanen, profil aero/power, skor kesulitan menyalip 1-5, panjang lap) dan `data/external/lineup_2027.csv` (22 mobil / 11 tim).
- **Normalisasi Sesi & Skema Ketat (`schema.py`, `ingest.py`):** Seluruh variasi penamaan sesi historis (termasuk `Sprint Shootout` / `SS` di 2023 dan `Sprint Qualifying` 2021-2022) dinormalisasi ke 7 kode kanonis: `FP1`, `FP2`, `FP3`, `SQ`, `S`, `Q`, `R`. Setiap tabel divalidasi dengan skema PyArrow ketat, deduplikasi *primary key*, dan *incremental upsert* agar aman dari *rate limit* saat operasional mingguan.
- **Korpus Silver Tervalidasi (`data/raw/`, 2018-2026):**
  - `events`: **174** seri Grand Prix terjadwal (`2018-2026`).
  - `session_results`: **13,256** baris klasifikasi, posisi grid, Q1/Q2/Q3, dan status DNF/DSQ.
  - `laps`: **315,729** baris telemetri lap-per-lap (waktu sektor, speed trap, kompon ban, nomor stint, usia ban, `is_pit_in_lap`, `is_pit_out_lap`, `track_status`).
  - `weather`: **57,092** baris suhu aspal, suhu udara, dan curah hujan.

### Tahap 2: Dynamic Bayesian State-Space Ratings & 2-Tier Regime Reset (`features/bayesian_ratings.py`)
Untuk memisahkan kontribusi **skill pembalap** dari **kecepatan mobil konstruktor** tanpa kebocoran masa depan, setiap observasi pace kualifikasi dan balapan dimodelkan dengan *Joint Linear-Gaussian Kalman Filter* berkorelasi silang (*full driver-car cross-covariance*):

$$y_{i,c,t} = \theta_{\text{driver}}[i, t] + \theta_{\text{car}}[c, t] + \varepsilon_{i,c,t}$$

di mana $y_{i,c,t}$ adalah selisih pace dalam sesi relatif terhadap median grid (dalam persen; nilai positif berarti lebih cepat dari median).
- **Strict Pre-Round Emission:** Sistem selalu mengeluarkan prior $(\mu_{t|t-1}, \sigma_{t|t-1})$ **sebelum** mengobservasi sesi apa pun pada ronde ke-$t$.
- **Garis Keturunan Konstruktor (*Canonical Lineage*):** State mobil tetap berlanjut lintas rebranding komersial (mis. `Renault -> Alpine`, `Sauber -> Alfa Romeo -> Kick Sauber -> Audi`), sedangkan tim baru seperti `Cadillac (2026)` diinisialisasi dengan ketidakpastian prior tinggi ($\sigma_{\text{car}} = 1.10$).
- **Mekanisme 2-Tier Regulation Reset (`RegimeResetConfig`):**
  - *Transisi Musim Normal:* peluruhan mobil $\gamma_{\text{car}} = 0.85$, *process noise* $\sigma = 0.35$ (skill pembalap $\gamma_{\text{drv}} = 0.96, \sigma = 0.09$).
  - **Major Reset (`2022`, `2026`):** penyusutan kuat performa mobil ($\gamma_{\text{car}} = 0.40$, *noise* $\sigma = 0.90$) agar model cepat beradaptasi saat perombakan sasis/regulasi total.
  - **Moderate Powertrain/Energy-Split Reset (`2027`):** penyusutan menengah ($\gamma_{\text{car}} = 0.70$, *noise* $\sigma = 0.55$) yang dikalibrasi terhadap dokumen regulasi FIA 2027 (`docs/2027_regulations_impact.md`: *ICE fuel flow* $+5\%$ menjadi `3,150 MJ/h`, batas turbo `5.0 barA`, MGU-K bertingkat `300/250/350 kW`, ES `4.5 MJ`, serta mekanisme ADUO).
- **Robust Outlier Guardrail:** Residual di atas ambang Huber (`0.90%`) atau sesi basah (`2.0x` varians), proxy (`1.8x`), dan Sprint (`1.6x`) otomatis dinaikkan varians observasinya agar tabrakan atau insiden acak tidak merusak estimasi pace kering.

### Tahap 3: Gold Causal Feature Store (`features/build_dataset.py`, `session_pace.py`)
Setiap checkpoint hanya mengakses sesi yang sudah sah selesai sebelum target prediksi, diverifikasi otomatis lewat `tests/test_no_leakage.py`:

| Checkpoint | File Gold Parquet (`data/processed/`) | Baris | Kolom | Ronde | Sinyal Utama yang Diizinkan |
| :--- | :--- | :---: | :---: | :---: | :--- |
| **`CP-0`** | `features_cp0_preweekend.parquet` | 3,165 | 67 | 156 | Prior Kalman Bayesian, EWMA 3/5 seri, *EB Circuit Affinity*, DNF/SC historis (0 lap latihan) |
| **`CP-S1`** | `features_cp_sprint_pole.parquet` | 492 | 64 | 24 | `CP-0` + *FP1 Quali-Sim*, speed-trap Z-score, suhu aspal |
| **`CP-S2`** | `features_cp_sprint_win.parquet` | 551 | 71 | 27 | `CP-S1` + *Sprint Grid (SQ)*, gap SQ ke pole, *FP1 Long-Run Pace* |
| **`CP-Q`** | `features_cp_main_pole.parquet` | 3,103 | 66 | 153 | `CP-0` + telemetri `FP1-FP3` (atau `FP1+SQ+S`), *fuel-corrected pace*, flag *Rookie FP1* |
| **`CP-R`** | `features_cp_main_win.parquet` | 3,103 | 73 | 153 | `CP-Q` + *Main Grid*, gap kualifikasi, penalti grid, interaksi `Grid x Overtaking x Wet` |

### Tahap 4: 5 Famili Model Listwise & Simulator Strategi (`models/`, `strategy/`)
Alih-alih klasifikasi biner per pembalap yang mengabaikan kompetisi satu grid, seluruh famili model memprediksi skor *listwise* yang dinormalisasi via **Group Softmax** pada ukuran grid variabel $N_g \in [18, 24]$ sehingga $\sum_{i=1}^{N_g} p_{g,i} = 1$:

1. **Heuristic Listwise Anchor (`baselines.py`):** Jangkar domain tanpa varians (kombinasi prior Bayesian, posisi grid, dan sinyal FP) yang menjaga stabilitas pada awal musim setelah reset regulasi.
2. **Plackett-Luce Conditional Logit (`baselines.py`):** Model parametrik linear dengan *listwise negative log-likelihood* dan regularisasi L2 (`l2_penalty = 1.5`).
3. **Listwise Softmax LightGBM (`listwise_gbdt.py`):** Gradient boosted trees dengan *custom objective* per sesi (`grad = p - y`, `hess = max(p(1-p), 1e-6)`), augmentasi fitur relatif `__rel_to_best` terhadap pembalap tercepat di sesi yang sama, regularisasi ketat untuk skala data F1 (`max_depth = 3`, `num_leaves = 7`, `min_child_samples = 30`, `reg_alpha = 1.2`, `reg_lambda = 6.0`, `lr = 0.035`), *chronological early stopping* (`35` ronde), serta atribusi eksak **Native TreeSHAP** (`pred_contrib = True`).
4. **Permutation-Equivariant Self-Attention Neural Set-Ranker (`set_ranker.py`):** Memproses seluruh grid $X_g \in \mathbb{R}^{N_g \times D}$ secara simultan melalui *scaled dot-product cross-driver attention* tanpa *positional encoding* sehingga 100% *permutation-equivariant*:
   $$H_0 = \text{GELU}(\text{LN}(X_g W_{\text{in}} + b_{\text{in}})), \quad A = \text{softmax}\!\left(\frac{Q K^\top}{\sqrt{d}}\right), \quad s_g = \text{LN}(H_0 + (A V) W_o) w_{\text{head}} + X_g w_{\text{skip}}$$
   Konfigurasi ringan (`d_model = 24`, AdamW `lr = 0.012`, `weight_decay = 0.08`, `skip_l2 = 0.60`, `dropout = 0.15`) dilengkapi *dual backend* PyTorch dan mesin *vectorized pure-NumPy analytical backpropagation* yang teruji akurasi gradiennya terhadap *finite differences* (`< 1e-5`) dan *permutation equivariance* (`< 1e-11`).
5. **Physics & Monte Carlo Race Strategy Engine (`strategy/`):**
   - `tyre_pace.py`: Estimasi kausal *pit lane loss*, selisih waktu eksekusi kru pit tiap tim, kurva degradasi kompon `SOFT`/`MEDIUM`/`HARD` terkoreksi *fuel burn* dan suhu aspal, serta inferensi sisa set ban baru (`H·M·S`) dari sesi pra-balapan.
   - `quali_time.py`: Proyeksi waktu lap kualifikasi (`M:SS.mmm`) dengan rentang ketidakpastian P10-P90 berbasis *track evolution* FP ke Q dan patokan sirkuit historis (median error pole **`0.618 detik`** pada `N = 137` sesi `2022-2026`).
   - `simulator.py`: Optimasi strategi kering legal FIA (minimal 2 kompon berbeda: `1-Stop` vs `2-Stop`, penentuan *pit window* pada titik *crossover* degradasi dengan median error pit pertama **`4.0 lap`**) dan simulasi balapan **Monte Carlo** (`1,200` iterasi mencakup variasi start Lap 1, *dirty air* berdasarkan skor menyalip sirkuit, risiko *slow pit stop*, kompresi Safety Car/VSC, dan DNF) untuk menghasilkan `prob_strategy_sim`.
- **Pooled Main + Sprint Transfer Learning (`pooled_sprint.py`):** Karena sampel Sprint terbatas (`N = 18` pada `2024-2026`), model ML `CP-S1` dan `CP-S2` dilatih pada gabungan sesi Main + Sprint (`sprint_weight = 2.0`, `main_weight = 1.0`, indikator `is_sprint_session`) sambil membuang sesi Main dari akhir pekan yang sama agar tetap 100% kausal.

### Tahap 5: Evaluasi Kausal, Kalibrasi OOF, & Log-Opinion Pool Stacking (`calibration.py`, `ensemble.py`)
- **Strict Expanding-Window Backtest (`evaluation/backtest.py`):** Evaluasi kronologis `2022 R01 -> 2026 R23` (`115` balapan utama + `18` sprint). Setiap ronde uji hanya melatih ulang rating, *preprocessor*, model, kalibrator, dan bobot ensemble pada ronde-ronde sebelumnya.
- **Kalibrasi & Survival Post-Processing (`calibration.py`):**
  1. *Softmax Temperature Scaling* (optimasi `L-BFGS-B` pada logit OOF historis) menjaga urutan peringkat sambil menurunkan Log-Loss dan ECE.
  2. *DNF Survival Redistribution & Safety-Car Aleatoric Floor* mendistribusikan ulang peluang ketika kandidat berisiko DNF dan menambahkan *floor* varians SC (otomatis kembali ke identitas bila tidak menurunkan OOF Log-Loss).
- **Causal Log-Opinion Pool Ensemble (`ensemble.py`):** Menggabungkan probabilitas terkalibrasi dari seluruh famili model pada ruang log-odds dengan bobot simpleks teratur (`weight_shrinkage_l2 = 0.08`):
  $$z_{\text{ens}}(g, i) = \frac{1}{T} \sum_{m=1}^{M} w_m \log\!\left(\text{clip}(p_m(g, i), 10^{-6}, 1)\right), \quad p_{\text{ens}}(g) = \text{softmax}(z_{\text{ens}}(g))$$
- **Promotion Guardrail:** Ensemble hanya dipromosikan menggantikan model tunggal terbaik jika secara ketat menurunkan Log-Loss OOF. Seluruh **6/6 checkpoint** lolos promosi, dan integrasi `Strategy-MonteCarlo` (bobot `16.2%`) pada `CP-R_main_win` memperbaiki Log-Loss lebih lanjut dari `1.2140` ke **`1.1878`** (termasuk perbaikan **`-0.1042`** pada 49 balapan *upset* non-pole).

---

## 3. Rutinitas Operasional Mingguan Musim 2027 (Command CLI `.\f1`)

### Setup Environment (Sekali Saja, Windows PowerShell)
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
| **Jumat (Setelah FP1 / FP2)** | Tarik telemetri FP terbaru -> update fitur checkpoint -> prediksi *Sprint Pole* (`CP-S1`) / *Main Pole* (`CP-Q`) | `.\f1 live 1` |
| **Sabtu (Setelah SQ / FP3 / Quali)** | Tarik sesi kualifikasi terbaru -> prediksi *Sprint Win* (`CP-S2`) atau *Main Race Winner* (`CP-R`) | `.\f1 live 1` |
| **Senin (Setelah Race Selesai)** | **Tarik hasil Race terakhir + Update Bayesian Ratings + Fast Retrain seluruh model (~25 detik)** | `.\f1 retrain 2027` |
| **Jumat / Sabtu Seri Berikutnya (`r+1`)** | Tarik sesi terbaru seri berikutnya & prediksi memakai model terbaru | `.\f1 live 2` |

*(Tips: Jika lupa menjalankan `.\f1 retrain 2027` di hari Senin, cukup tambahkan flag `-r` saat prediksi seri berikutnya: **`.\f1 live 2 -r`**, yang otomatis menarik sesi selesai sebelumnya, retrain kausal, lalu memprediksi seri ke-2.)*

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

Setiap eksekusi prediksi otomatis dikelompokkan rapi per **Musim -> Ronde -> Sesi** di `reports/predictions/<season>/R<round>_<Event>/<Session>/` (mis. `reports/predictions/2027/R01_Australian_Grand_Prix/CP-0_Main_Race_Winner/`):
- `report.pdf` (dokumen editorial cetak A4 berbahasa Inggris berbasis HTML5+SVG yang dipisahkan spesifik per jenis sesi tanpa redundansi: **Qualifying 4 halaman** [Briefing Pole, Klasemen 22 Mobil + Proyeksi Waktu Lap, Peta Cut-Off Q1/Q2/Q3 & Duel Rekan Setim, SHAP + Glosarium]; **Main Race 5 halaman** [Briefing Balapan, Klasemen 22 Mobil + Podium %, Strategi Pit Stop Pirelli & Sisa Ban, Telemetri Detail Race Pace per Lap & Gap Kumulatif, SHAP + Glosarium]; **Sprint Race 4 halaman** [Briefing 100 km, Klasemen 22 Mobil, Kurva Crossover Soft vs Medium Stint Tunggal, SHAP + Glosarium])
- `prediction_card.png` (Top-10 Contenders + Konsensus Model + Local Exact TreeSHAP dengan nama formal & keterangan singkatan)
- `race_card.md` (ringkasan briefing balapan berbahasa Inggris termasuk tabel strategi atau proyeksi kualifikasi)
- `predictions.csv` & `predictions.json` (seluruh 22 mobil, *implied fair odds*, rencana pit stop, dan proyeksi waktu kualifikasi)

---

## 4. Ringkasan Hasil Benchmark (`2022-2026`, Strict Causal Expanding Window)

Seluruh metrik dihitung ketat secara *out-of-fold* tanpa kebocoran masa depan (`115` balapan utama `2022-2026`, `18` sprint `2024-2026`). Uniform random baseline: `LL = 2.9957` (20 mobil) / `3.0910` (22 mobil).

| Task / Checkpoint | `N` | Best Single Model (LL) | **Causal-Ensemble LL** | Ensemble Brier / ECE | Top-1 / Top-3 | Guardrail Decision |
| :--- | :---: | :--- | :---: | :---: | :---: | :---: |
| **`CP-0` Main Pole** | 115 | Plackett-Luce (`1.7705`) | **`1.7569`** (`+0.0135`) | `0.7642 / 0.0062` | `35.7% / 79.1%` | **PROMOTE_ENSEMBLE** |
| **`CP-Q` Main Pole** | 115 | Listwise-LGBM (`1.6790`) | **`1.6387`** (`+0.0402`) | `0.7154 / 0.0033` | `43.5% / 78.3%` | **PROMOTE_ENSEMBLE** |
| **`CP-0` Main Win** | 115 | Heuristic (`1.5295`) | **`1.5211`** (`+0.0084`) | `0.6928 / 0.0067` | `46.1% / 80.9%` | **PROMOTE_ENSEMBLE** |
| **`CP-R` Main Win** | 115 | Listwise-LGBM (`1.2157`) | **`1.1878`** (`+0.0279`*, 5-Model+Strategy) | **`0.5655 / 0.0094`** | `53.0% / 93.0%` | **PROMOTE_5MODEL_ENSEMBLE** |
| **`CP-S1` Sprint Pole**\* | 18 | Heuristic (`1.8871`) | **`1.8840`** (`+0.0032`) | `0.8002 / 0.0129` | `27.8% / 72.2%` | **PROMOTE_ENSEMBLE** |
| **`CP-S2` Sprint Win**\* | 18 | Heuristic (`0.9932`) | **`0.9894`** (`+0.0038`) | **`0.4923 / 0.0189`** | **`72.2% / 94.4%`** | **PROMOTE_ENSEMBLE** |

*\*Model ML pada `CP-S1` & `CP-S2` menggunakan **Pooled Main + Sprint Transfer Learning** (menurunkan Log-Loss `Listwise-LGBM` sebesar `-0.257` di `CP-S1` dan `-0.230` di `CP-S2`). Pada `CP-R Main Win`, penambahan **Strategy-MonteCarlo** (bobot kausal `16.2%`, `T = 0.8622`) menurunkan Log-Loss OOF dari `1.2140` ke **`1.1878`** (`-0.0262` keseluruhan, **`-0.1042`** pada 49 balapan upset non-pole, dan **`-0.0278`** pada musim regulasi baru 2026).*

### Highlight Stress Test Musim Regulasi Baru `2026` (22 Mobil) & Formal Ablation
- **`CP-R` Main Win (2026, `N=23`):** `5-Model Strategy-Integrated Ensemble` mencapai **Log-Loss = `1.1116`**, **Brier = `0.5132`**, **Top-3 = `95.7%` (`22/23`)** (vs 4-Model Ensemble `LL = 1.1394`, `Brier = 0.5204`).
- **Formal Ablation Study (`CP-Q`):** Menghapus *FP Telemetry* memperburuk `2026 R1-R5` sebesar `+0.4790`, menghapus *2-Tier Regime-Reset Inflation* memperburuk `+0.1850` (`2026 R1-5`) & `+0.3324` (`2022 R1-5`), dan menghapus *Bayesian State-Space Ratings* memperburuk `+1.1101` (`2022 R1-5`).

![Master Benchmark & Promotion Guardrail](reports/notebook_outputs/04_neural_ensemble_ablation/03_full_model_family_benchmark.png)

---

## 5. Executed Notebooks & Reproducibility

Seluruh **5 notebook eksplorasi, validasi, eksperimen, & demo live** telah dieksekusi penuh (0 error) dengan seluruh grafik (`.png`) & tabel (`.csv`) tersimpan rapi di **`reports/notebook_outputs/`**:

| Notebook | Cakupan | Folder Output Terpadu |
| :--- | :--- | :--- |
| [`01_eda_data_audit.ipynb`](notebooks/01_eda_data_audit.ipynb) | Multi-Season EDA (`2018-2026`, 156 GP), Grid->Win, DNF/Wet, Telemetri 2026 | `reports/notebook_outputs/01_eda/` |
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

# Jalankan ulang Full Backtesting, Ensemble, Ablation Study, & Evaluasi Strategi
.\.venv\Scripts\python.exe scripts/run_sprint3_backtest.py
.\.venv\Scripts\python.exe -u scripts/run_sprint4_experiments.py
.\.venv\Scripts\python.exe scripts/run_sprint6_strategy_eval.py

# Jalankan seluruh 60 unit, strategy, anti-leakage, gradient-check, & CLI tests
.\.venv\Scripts\python.exe -m pytest -v
```

---

## 6. Struktur Proyek
```text
├── f1.cmd                    # Wrapper CLI singkat (.\f1 pre / live / strategy / retrain / replay / circuits)
├── configs/                  # Konfigurasi musim, target, regime-reset, & regulasi FIA 2027
├── data/
│   ├── cache/                # Cache lokal Fast-F1 & OpenF1 (diabaikan git)
│   ├── external/             # circuits.csv (37 sirkuit) & lineup_2027.csv (22 mobil / 11 tim)
│   ├── raw/                  # Silver Parquet per musim 2018-2026 (diabaikan git)
│   └── processed/            # Gold Feature Store & OOF predictions (diabaikan git)
├── docs/
│   ├── assets/               # Diagram arsitektur VectorCraft (system_architecture.png / .svg / .vectorcraft)
│   └── 2027_regulations_impact.md
├── models/                   # Bundle produksi terlatih & Bayesian state cache (diabaikan git)
├── notebooks/                # 5 notebook analisis & eksperimen tereksekusi penuh (01-05)
├── reports/
│   ├── notebook_outputs/     # Seluruh grafik PNG & tabel CSV terorganisir per notebook
│   ├── predictions/          # Output prediksi terstruktur <musim>/R<ronde>_<Event>/<sesi>/ (PDF, PNG, MD, CSV, JSON)
│   └── sprint6_strategy_metrics.json
├── scripts/                  # Backfill, runner evaluasi/ablation/strategi, & notebook executor
├── src/f1_predictor/         # Kode produksi modular (data, features, models, strategy, evaluation, cli, predict_2027, feature_labels, pdf_report, reporting)
└── tests/                    # 60 automated unit, strategy, anti-leakage, gradient-check, & CLI tests
```
