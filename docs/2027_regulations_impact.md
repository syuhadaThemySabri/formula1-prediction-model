# Analisis Dampak Regulasi FIA F1 Musim 2027 terhadap Pemodelan Prediksi & Feature Engineering

**Sumber Primer:** Dokumen resmi FIA 2027 Formula 1 Regulations yang diterbitkan pada **10 Desember 2026** di folder `fia_regulations/`:
- **Section A** — General Regulatory Provisions (Issue 01, 2026-12-10)
- **Section B** — Sporting Regulations (Issue 02, 2026-12-10)
- **Section C** — Technical Regulations (Issue 05, 2026-12-10) — menggunakan konvensi warna *Purple* (perubahan vs 2026 dari edisi sebelumnya) dan *Pink* (perubahan terbaru disetujui WMSC 10/12/2026)
- **Section D** — Financial Regulations: F1 Teams (Issue 01, 2026-12-10)
- **Section E** — Financial Regulations: PU Manufacturers (Issue 01, 2026-12-10)
- **Section F** — Operational Regulations (Issue 02, 2026-12-10)

---

## 1. Ringkasan Eksekutif: Jenis Transisi Regulasi 2026 → 2027

Berbeda dari **2021 → 2022** (*ground-effect reset*) dan **2025 → 2026** (*full chassis + PU + active aero revolution*), transisi **2026 → 2027** secara resmi adalah **Moderate / Targeted Powertrain & Energy-Split Reset** di atas arsitektur sasis-aero 2026 yang stabil:
1. **Pergeseran Hybrid Split ke arah ICE + Tiered MGU-K Deployment (`C5.2`, `C5.3`, `C5.4`):** Bahan bakar ICE naik **+5,0%** (`3000 → 3150 MJ/h`), tekanan boost naik **+4,2%** (`4,8 → 5,0 barA`), kapasitas usable baterai ES naik **+12,5%** (`4,0 → 4,5 MJ`), batas DC ERS-K naik (`350 → 375 kW`), rasio kompresi `16.0:1` dikunci ketat pada suhu operasi panas **130°C** (menutup celah ekspansi termal awal 2026), sementara **daya propulsi MGU-K normal dipangkas menjadi `300 kW`** (dan `250 kW` di sektor tertentu) dengan **`350 kW` dikhususkan untuk Overtake Mode**!
2. **Mekanisme Overtaking Berubah Drastis antara Dry vs Wet (`B7.1`, `B7.2`, `C5.2.8`):** DRS tidak lagi ada; seluruh mobil menggunakan **Active Aero** (`Corner Mode` vs `Straight Mode`) di Activation Zones. Keunggulan menyalip kini berasal dari **Overtake Mode** (+50 hingga +100 kW keunggulan daya listrik + ekstra 0,5 MJ/lap harvest), tetapi **dinonaktifkan total saat Low Grip (hujan)** dan Active Aero dibatasi ke *Partial Activation* saja.
3. **Skala Grid 22 Mobil & Format Sporting (`A2`, `B2`, `B3.5`, `B6`, `B8`):** Regulasi 2027 secara eksplisit menetapkan format kualifikasi berbasis **22 mobil (11 tim)** dengan eliminasi **6 mobil di Q1/SQ1 dan 6 mobil di Q2/SQ2**, durasi **Q3 = 13 menit**, **jarak Race = 290 km** (Monaco 260 km; baru kembali ke 305 km di 2028), **Split Parc Fermé** di Sprint Weekend, serta alokasi PU transisi `+1 unit` (termasuk kategori baru **PU-ANC**) tanpa penalti grid musiman khusus gearbox.

---

## 2. Analisis Mendalam per Domain Regulasi

### 2.1 Power Unit, Hybrid Split, & ADUO (`Section C Art. C5`, `Appendix C5`, `Appendix C7`, `Section E`, `Section F5`)

| Parameter Teknis | Regulasi 2026 (Lama) | Regulasi 2027 (Aktif) | Arah 2028 (`App. C7`) | Referensi Pasal |
| :--- | :--- | :--- | :--- | :--- |
| **Max Fuel Energy Flow (ICE)** | `3000 MJ/h` | **`3150 MJ/h` (+5,0%)** *(max 550 MJ/h/cyl)* | `3400 MJ/h` | `C5.2.3` (p. C72) |
| **Fuel Energy Flow (<10.500 rpm)** | `0.27*N + 165` | **`0.284*N + 168` MJ/h** | `0.306*N + 187` | `C5.2.4` (p. C72) |
| **Turbo Boost Pressure Max** | `4.8 barA` | **`5.0 barA` (+4,2%)** | `5.5 barA` | `C5.3.2` (p. C76) |
| **Compression Ratio Limit** | `16.0:1` *(ambient → 130°C per 1 Jun 2026)* | **`16.0:1` permanen di 130°C** *(deduksi dead-volume 1.2)* | `16.0:1` | `C5.4.3` (p. C77) |
| **Absolute ERS-K DC Power** | `350 kW` | **`375 kW` (+7,1%)** *(regen/headroom)* | `400 kW` | `C5.2.7` (p. C72) |
| **ERS-K Propulsion Cap (Quali / SQ / Race Normal)** | Kurva taper kecepatan (`1800−5v`, 0 @ 345 kph) | **`300 kW`** *(power-limited Q/SQ & non-Overtake Race/Sprint)*; **`250 kW`** di sektor sirkuit tertentu | Kurva `FIA-F1-DOC-111` | `C5.2.8 ii–iii` (p. C72–73) |
| **ERS-K Propulsion Cap (Overtake Mode)** | `350 kW` taper ke 0 @ 355 kph | **`350 kW`** saat Overtake aktif di Race/Sprint | Kurva `FIA-F1-DOC-111` | `C5.2.8 i` (p. C72) |
| **ES Usable ΔSoC Window** | `4.0 MJ` | **`4.5 MJ` (+12,5%)** | `5.0 MJ` | `C5.2.9` (p. C73) |
| **Max Recharge per Lap (CU-K)** | `8.5 MJ` *(7 MJ low-brake; ≥4 MJ Q/SQ; +0.5 MJ Overtake)* | **Tetap `8.5 MJ`** *(10 MJ SC/outlap; unlimited SC Low Grip)* | Sama | `C5.2.10` (p. C73), `B7.2.1c` |
| **Max Total Power Reduction (Derating)** | `700 kW` | **`725 kW`** *(rate ≤50 kW/s jika >3500 m power-limited, else 100 kW/s)* | `750 kW` | `C5.12.6` (p. C83) |
| **Fuel & MGU-H** | 100% Advanced Sustainable Fuel, tanpa MGU-H | **Sama** (`C16.1.2`, Single ICE mode `C5.23`) | Sama | `C16.1`, `C5.23` |

#### Mekanisme Homologasi & Konvergensi PU — ADUO (`Appendix C5 Art. 3–4`, pp. C261–C266)
- Homologasi PU berlaku 2026–2030, namun pabrikan PU dapat melakukan:
  1. **Upgrade tahunan terjadwal** di awal musim 2027 (`App. C5 Art. 3.2`, mengacu tabel `App. C4`);
  2. **Modifikasi kepatuhan regulasi** (`Art. 3.4`) untuk menyesuaikan mesin terhadap kenaikan `3150 MJ/h`, `5.0 barA`, `4.5 MJ`, dan `375 kW`;
  3. **ADUO (Additional Development and Upgrade Opportunities — `Art. 4`):** FIA mengevaluasi *ICE Performance Index* setiap pabrikan pada 3 periode (**Period 1: R1–6, Period 2: R7–12, Period 3: R13–18**). Pabrikan yang tertinggal **2%–4%** mendapat **+1 upgrade di musim N dan +1 di N+1**; tertinggal **≥4%** mendapat **+2 di musim N dan +2 di N+1**, disertai tambahan jam test bench (`F5.2.7`) dan kelonggaran Cost Cap (`E4.1(t)`).
- **Implikasi Strategis:** Pabrikan PU yang tertinggal di 2026 kemungkinan besar membawa paket upgrade ADUO + adaptasi ICE 3150 MJ/h saat memasuki Round 1 musim 2027, dan kembali bisa melompat setelah Round 6/12. Selain itu, seluruh tim pelanggan wajib menerima spesifikasi PU dan software identik dengan tim pabrikan (`App. C5 Art. 1.4`).

#### Rekomendasi Kalibrasi *Regime-Reset* (2026 → 2027) untuk Sprint 2
Alih-alih menggunakan satu nilai *reset* yang sama untuk semua tahun regulasi, model **Dynamic Bayesian State-Space** harus menerapkan **2 tingkat reset**:
- **Major Reset (`[2022, 2026]`):** Perubahan total arsitektur sasis + aero + (untuk 2026) PU → shrinkage kuat pada rating mobil ($\gamma_{\text{car}} \approx 0.35\text{–}0.45$) dan inflasi varians $\sigma^2_{\text{car}}$ besar.
- **Moderate / Powertrain-Weighted Reset (`[2027]`):** Arsitektur sasis/aero tetap berlanjut dari 2026, namun keseimbangan ICE vs MGU-K berubah + ADUO 2026 masuk di awal 2027 → **shrinkage moderat ($\gamma_{\text{car}} \approx 0.65\text{–}0.75$)** dengan inflasi varians $\sigma^2_{\text{car}}$ menengah (lebih tinggi daripada antar-musim normal, lebih rendah daripada 2022/2026), sehingga prior mobil 2026 tetap informatif di CP-0 namun model tetap adaptif cepat pada Round 1–4 musim 2027, terutama di sirkuit sensitif power.

---

### 2.2 Aerodinamika, Active Aero, Bobot/Dimensi, & Overtaking (`Section B Art. B7`, `Section C Art. C2, C3, C4, C10`)

- **Dimensi & Massa (Stabil dari 2026):**
  - Lebar maksimum: **1900 mm** (`2 × 950 mm`, `C2.3.1`), Wheelbase maks: **3400 mm** (`C2.3.3`), Pelek 18 inci dengan ban lebih ramping (mounting width depan `315 mm`, belakang `401.3 mm`, `C10.7.2`).
  - Massa minimum (`C4.1`): **726 kg + Nominal Tyre Mass** di `SQ`/`Q`, dan **724 kg + Nominal Tyre Mass** di sesi lainnya (Driver + ballast min **82 kg**, `C4.5.2`; Heat Hazard menambah **+5 kg** di Race/Sprint atau **+2 kg** di sesi lain, `C4.6`).
- **Active Aero (`Driver Adjustable Bodywork` — `B7.1`, `C3.10.10`, `C3.11.6`):**
  - Seluruh mobil mengoperasikan **Corner Mode** (high downforce) dan **Straight Mode** (low drag pada Front Wing & Rear Wing sekaligus) di *Activation Zones* tanpa syarat gap 1 detik.
  - **Perubahan 2027:** Waktu transisi maksimum Rear Wing diperketat dari ~~400 ms~~ → **300 ms** (`C3.11.6d`, p. C44) dan jumlah hanger RW Flap dinaikkan (`4 → 8`, `C3.11.7a`) guna kestabilan aero saat snap-back ke Corner Mode.
  - **Kondisi Low Grip (Hujan) (`B7.1.1d`, `B7.1.2b`):** Hanya **Partial Activation** (Front Wing Straight Mode, Rear Wing tetap Corner Mode) yang diizinkan di *Low Grip Activation Zones*.
- **Overtaking & Korelasi `Grid → Win` (`B7.2`, `C5.2.8`):**
  - Karena Active Aero berlaku universal, pembeda utama saat menyalip adalah **Overtake Mode**: mobil dalam batas *Detection Gap* di *Detection Line* mendapat **350 kW** vs **300 kW** (normal) atau **250 kW** (sektor terbatas) = **surplus +50 hingga +100 kW** plus **+0,5 MJ/lap** tambahan recharge.
  - **Dampak 2027 pada Dry Race:** Delta daya Overtake (+50/+100 kW) jauh lebih tegas dibandingkan 2026 (ketika mobil tanpa Overtake pun mendapat 350 kW sebelum taper kecepatan) → di sirkuit dengan lurusan panjang / sektor terbatas 250 kW, **overtaking dry cenderung lebih mudah** dibanding era DRS lama, sehingga sedikit melemahkan dominasi mutlak Grid P1 di sirkuit *power*.
  - **Dampak 2027 pada Wet / Low Grip Race (`B7.2.2d`):** Overtake Mode **dinonaktifkan total** saat Low Grip! Akibatnya interaksi `is_wet × grid_position × circuit_overtaking_difficulty` menjadi sangat krusial: menyalip di trek basah tanpa bantuan energi ekstra jauh lebih sulit, menaikkan nilai posisi start (*track position*) dan skill hujan pembalap.
  - **Divergensi Quali vs Race:** Di `Q`/`SQ`, batas daya propulsi pada periode power-limited adalah **300 kW** (`C5.2.8 ii`), sedangkan Race Overtake adalah **350 kW** dan Race sektor terbatas **250 kW** → *Straight-line speed trap* di Quali vs Race memiliki dinamika deployment berbeda yang perlu dinormalisasi per-sesi (*within-session rank / z-score*).

---

### 2.3 Sporting, Format Sesi, Ban, Penalti Grid, & Operational (`Section A`, `Section B`, `Section F`)

| Aspek Sporting | Ketentuan Resmi 2027 | Referensi Pasal | Implikasi Pemodelan & Pipeline |
| :--- | :--- | :--- | :--- |
| **Jumlah Mobil & Eliminasi Quali** | Basis **22 mobil (11 tim)** (maks 24). Eliminasi **6 mobil di Q1/SQ1** (P17–P22), **6 mobil di Q2/SQ2** (P11–P16), **10 mobil di Q3/SQ3**. | `A2.1.3`, `B2.2.2–B2.2.3`, `B2.4.2–B2.4.3` | **WAJIB variable grid size $N \in [18, 24]$** (tidak boleh hardcode 20 mobil di normalisasi, Listwise GBDT, maupun Neural Set-Ranker!). |
| **Normal Weekend (Standard Format)** | Hari 1: `FP1` (60m), `FP2` (60m; 90m jika ICTT). Hari 2: `FP3` (60m), `Q` (Q1 18m / Q2 15m / **Q3 13m**). Hari 3: `R`. | `B2.1.1`, `B2.4.1–B2.4.2` | Sesuai 100% dengan checkpoint `CP-0 → CP-Q → CP-R`. Q3 kini 13 menit (+1m vs era lama). |
| **Sprint Weekend (Alternative Format)** | Hari 1: `FP1` (60m), `SQ` (12m/10m/8m, jeda 2.5–3.5 jam pasca FP1). Hari 2: `S` (100 km, maks 1 jam), `Q` (3–4 jam pasca Sprint). Hari 3: `R`. | `B2.1.2`, `B2.2`, `B2.3`, `B2.4.1b` | Sesuai 100% dengan `CP-0 → CP-S1 → CP-S2 → CP-Q → CP-R`. |
| **Split Parc Fermé (Sprint)** | Parc Fermé 1: `SQ → Sprint`. Terbuka setelah Sprint! Parc Fermé 2: `Q → Race`. | `B3.5.1` (p. B29) | Tim dapat mengubah setup antara Sprint Race dan Main Qualifying → `CP-Q (Sprint)` tetap punya ketidakpastian lebih tinggi dibanding `CP-R`. |
| **Jarak Race 2027** | Min **290 km** (Monaco **260 km**); baru kembali ke **305 km pada 2028** (`App. B5`). | `B2.5.2` (p. B23), `App. B5` (p. B94) | Jumlah lap race ~5% lebih pendek pada 2026–2027 → estimasi *fuel-corrected lap time* harus memakai jumlah lap aktual per event, bukan konstanta 305 km! |
| **Sistem Poin** | Race: `25-18-15-12-10-8-6-4-2-1` (tanpa poin bonus fastest lap). Sprint: `8-7-6-5-4-3-2-1`. | `A2.2.1–A2.2.2` (pp. A9–A11) | Tidak ada distorsi late pit stop untuk mengejar Fastest Lap di akhir Race. |
| **Alokasi Ban & Wajib 2 Kompon** | Normal: **13 dry** (2H/3M/8S), wajib Soft di Q3. Sprint: **12 dry** (2H/4M/6S), wajib **new Medium** di SQ1/SQ2 dan **Soft** di SQ3. Race: wajib ≥2 kompon dry (jika kering). | `B6.2.4`, `B6.3.6`, `B6.3.9` (pp. B55–B58) | Di Sprint Quali, pace SQ1/SQ2 selalu pada kompon **Medium baru** — penting untuk *compound-adjusted pace feature*! |
| **Alokasi PU & Penalti Grid** | Base: `3 ICE, 3 TC, 3 EXH, 2 ES, 2 PU-CE, 2 MGU-K, 5 PU-ANC` (baru di Iss 02!). **+1 ekstra per elemen pada 2026–2028** → **4 ICE, 4 TC, 4 EXH, 3 ES, 3 PU-CE, 3 MGU-K, 6 PU-ANC**. Penalti: +10 (ekstra ke-1), +5 (berikutnya), >15 = *back of grid* (berlaku untuk Race). | `B8.2.2–B8.2.6` (pp. B65–B67), `B2.5.4b` | Tambahan +1 elemen hingga 2028 menurunkan frekuensi penalti grid mekanis dibanding era 2023–2025, tetapi tetap penting melacak penalti grid pasca-Q (`grid_position - quali_position`). |
| **Gearbox** | Tidak ada penalti grid kuota musiman di `B8`; diatur homologasi 4 tahun dengan 1 upgrade (`C9.4.2`) & Parc Fermé (`B3.5.3`). | `B8`, `C9.4` (p. C113) | Tidak perlu fitur "gearbox pool penalty counter"; fokus pada *mechanical DNF rate* dan *pit-lane start* akibat pelanggaran parc fermé. |
| **Rookie / Young Driver FP1** | Wajib **2× per mobil (4 sesi/tim/musim)** di FP1 atau FP2 untuk pembalap dengan ≤2 start GP. | `B1.7.3` (p. B11) | Pembalap utama yang digantikan rookie di FP1 akan memiliki `fp1_laps == 0` — perlu flag `missed_fp1_for_rookie` agar tidak disalahartikan sebagai masalah reliabilitas mobil! |
| **Pre-Season Test & ATR** | Tes pra-musim: **4 hari beruntun** (1 mobil/tim/hari, `B11.2.7a`). ATR sliding scale tetap **70% (P1) → 115% (P10+/New Team)** (`F4.6.1`). | `B11.2.7a`, `F4.6.1` (p. F17) | ATR mendorong konvergensi sasis paruh kedua musim; fitur *constructor development trajectory* / rolling pace menjadi sangat bernilai. |

---

## 3. Matriks Pemetaan Regulasi 2027 → Fitur, Skema Data, & Arsitektur Model

| Temuan Regulasi 2027 | Dampak ke Skema Data (`data/raw/` & `data/external/`) | Fitur / Mekanisme Model yang Ditambahkan (Sprint 2+) |
| :--- | :--- | :--- |
| **22 Mobil / 11 Tim** (`B2.2`, `B2.4`) | Skema `session_results` & `laps` tidak membatasi jumlah baris per sesi; PK `(season, round, session_type, driver)`. | Normalisasi relatif berbasis ukuran grid sesi aktual (`n_drivers_in_session`), dynamic padding/masking di Listwise GBDT & Neural Set-Ranker. |
| **ICE +5% & MGU-K Tiered (`300/250/350 kW`)** (`C5.2`, `C5.3`) | Simpan penuh `speed_i1`, `speed_i2`, `speed_fl`, `speed_st` serta `sector1/2/3_time_sec` di `laps`. | `straight_to_corner_speed_ratio`, `speed_trap_zscore`, `sector_power_index`; **Moderate Reset 2027** ($\gamma_{\text{car}} \approx 0.70$) di Bayesian State-Space + interaksi `pu_manufacturer` jika tersedia. |
| **Active Aero + Overtake Mode (Disabled in Wet)** (`B7.1`, `B7.2`) | Jangan bergantung pada kolom telemetri `DRS` (legacy / tidak representatif di 2026+); simpan `rainfall`, `track_temp`, `air_temp` di `weather` & `overtaking_difficulty` di `circuits.csv`. | Interaksi `grid_position × circuit_overtaking_difficulty × is_wet_session` dan `is_post_2026_era` untuk menangkap perbedaan dinamika overtaking dry vs wet. |
| **Jarak Race 290 km (2026–2027) vs 305 km** (`B2.5.2`) | Simpan `laps_completed` di `session_results` & `lap_number` di `laps`. | *Fuel-corrected lap time* dihitung menggunakan `total_race_laps` aktual per balapan (bukan asumsi tetap 305 km). |
| **Split Parc Fermé & Wajib Medium SQ1/SQ2** (`B3.5.1`, `B6.3.9`) | Simpan `compound`, `tyre_life`, `fresh_tyre`, `raw_session_name`, `session_type` kanonis (`SQ`, `S`). | *Compound-adjusted pace* di `CP-S1/S2/Q`; fitur `is_sprint_weekend` & `checkpoint_stage` agar model membedakan kepastian setup sebelum/sesudah parc fermé. |
| **Rookie FP1 Mandate** (`B1.7.3`) | `session_results` mencatat seluruh pembalap yang benar-benar turun di FP1/FP2 (termasuk rookie). | Di Feature Store Sprint 2, identifikasi apakah regular driver digantikan di FP1 (`driver_missed_fp1_rookie`) agar rating & reliabilitas tidak terdistorsi. |
| **ADUO Mid-Season PU Upgrades** (`App. C5 Art. 4`) | `events` menyimpan `round` & `season`. | Process noise $\tau_{\text{car}}$ di Bayesian Kalman Filter dijaga cukup fleksibel sepanjang musim untuk menyerap lonjakan upgrade ADUO setelah R6 dan R12. |
