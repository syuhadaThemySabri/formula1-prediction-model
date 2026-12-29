# Laporan Audit Data Musim 2026 (Sprint 1 — Phase 1)

**Tanggal Audit:** 29 Desember 2026  
**Sampel Data:** Musim **2026** — **Round 1: Australian Grand Prix** (*Normal Weekend*: `FP1, FP2, FP3, Q, R`) dan **Round 2: Chinese Grand Prix** (*Sprint Weekend*: `FP1, SQ, S, Q, R`)  
**Artefak Silver Parquet (`data/raw/`):** `events_2026.parquet`, `session_results_2026.parquet`, `laps_2026.parquet`, `weather_2026.parquet`  
**Metadata Eksternal:** `data/external/circuits.csv` (32 sirkuit; 100% cocok untuk seluruh 23 event kalender 2026)

---

## 1. Ringkasan Eksekutif & Integritas Tabel Parquet

Seluruh 10 sesi dari 2 akhir pekan sampel berhasil di-ingest ke format Parquet ber-skema Arrow ketat (`src/f1_predictor/data/schema.py`) dengan **0 error** dan **0 duplikasi primary key**. Uji ulang *incremental ingestion* (`python -m f1_predictor.data.ingest --seasons 2026 --rounds 1 2`) berhasil melewati seluruh 10 sesi (`skipped_existing=10`) dalam <1 detik tanpa mengunduh ulang.

| Tabel (`data/raw/`) | Baris | Kolom | Primary Key | Duplikat PK | Status Validasi Arrow |
| :--- | ---: | ---: | :--- | ---: | :--- |
| `events_2026.parquet` | 23 | 20 | `(season, round)` | 0 | Lulus |
| `session_results_2026.parquet` | 220 | 23 | `(season, round, session_type, driver)` | 0 | Lulus |
| `laps_2026.parquet` | 5.220 | 31 | `(season, round, session_type, driver, lap_number)` | 0 | Lulus |
| `weather_2026.parquet` | 952 | 11 | `(season, round, session_type, time_sec)` | 0 | Lulus |

---

## 2. Kelengkapan Data per Sesi (Normal Weekend vs Sprint Weekend)

Seluruh sesi pada musim 2026 menampilkan **22 pembalap dari 11 tim** (`Alpine`, `Aston Martin`, `Audi`, `Cadillac`, `Ferrari`, `Haas F1 Team`, `McLaren`, `Mercedes`, `Racing Bulls`, `Red Bull Racing`, `Williams`). Eliminasi kualifikasi secara akurat mencerminkan aturan baru 22 mobil: **22 → 16 (Q2/SQ2) → 10 (Q3/SQ3)**.

| Round | Format | Sesi | Drivers | Pos Non-Null | Grid Non-Null | Q1 / Q2 / Q3 | DNF | Total Laps | LapTime % | S1/S2/S3 % | SpeedST % | Compound % | IsAccurate % | Weather Rows |
| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | ---: | ---: | :---: | ---: | ---: | ---: | ---: |
| 1 | Normal | `FP1` | 22 | 21 | 0 | — | 0 | 487 | 95.1% | 98.4 / 99.8 / 84.4 | 98.8% | 100.0% | 63.2% | 82 |
| 1 | Normal | `FP2` | 22 | 22 | 0 | — | 0 | 544 | 95.0% | 98.9 / 100.0 / 88.1 | 98.2% | 100.0% | 65.4% | 79 |
| 1 | Normal | `FP3` | 22 | 21 | 0 | — | 0 | 377 | 93.9% | 95.5 / 96.6 / 80.1 | 99.2% | 100.0% | 50.7% | 90 |
| 1 | Normal | `Q` | 22 | 19 | 0 | 19 / 16 / 9 | 0 | 359 | 91.6% | 94.7 / 96.7 / 73.3 | 99.4% | 100.0% | 46.8% | 95 |
| 1 | Normal | `R` | 22 | 22 | 22 | — | 5 | 1.008 | 99.5% | 99.4 / 99.8 / 99.3 | 93.4% | 99.6% | 85.8% | 148 |
| 2 | Sprint | `FP1` | 22 | 22 | 0 | — | 0 | 540 | 95.7% | 87.2 / 100.0 / 99.8 | 100.0% | 100.0% | 68.7% | 84 |
| 2 | Sprint | `SQ` | 22 | 21 | 0 | 21 / 16 / 10 | 0 | 257 | 91.4% | 81.3 / 100.0 / 99.6 | 100.0% | 100.0% | 78.2% | 60 |
| 2 | Sprint | `S` | 22 | 22 | 22 | — | 3 | 399 | 99.2% | 99.2 / 99.2 / 99.2 | 99.2% | 99.2% | 74.4% | 83 |
| 2 | Sprint | `Q` | 22 | 22 | 0 | 22 / 16 / 10 | 0 | 325 | 93.2% | 72.3 / 100.0 / 100.0 | 100.0% | 100.0% | 62.8% | 79 |
| 2 | Sprint | `R` | 22 | 22 | 22 | — | 7 | 924 | 99.5% | 99.2 / 99.5 / 99.5 | 99.5% | 99.7% | 81.5% | 152 |

*Catatan cuaca:* Seluruh 952 baris `weather_2026.parquet` memiliki **0% missing values** pada `air_temp`, `track_temp`, `humidity`, `pressure`, `rainfall`, `wind_direction`, dan `wind_speed`.

---

## 3. Temuan Kritis & Anomali Era 2026

### 3.1 Perubahan Akses Fast-F1 v3.10.0 (Autentikasi F1 TV pada `livetiming.formula1.com`)
- **Temuan:** Mulai Fast-F1 v3.9+/3.10.0, endpoint `livetiming.formula1.com` mengembalikan **HTTP `401 Unauthorized`** tanpa kredensial akun F1 TV aktif (`F1_USERNAME` / `F1_PASSWORD` atau `python -m fastf1 auth f1tv --authenticate`), sementara mirror `livetiming-mirror.fastf1.dev` mengembalikan **`404`**. Tanpa kredensial F1 TV, Fast-F1 hanya menyediakan jadwal (`events`) serta `session.results` untuk `Q`/`S`/`R` via backend Jolpica/Ergast, sedangkan `laps`, `weather_data`, `FP1–FP3`, dan `SQ` gagal dimuat (`DataNotLoadedError`).
- **Mitigasi Arsitektur yang Diterapkan:** `src/f1_predictor/data/ingest.py` (`--source auto`, default) secara otomatis memadukan **Fast-F1** (jadwal + hasil resmi Jolpica/Ergast + dukungan penuh F1 TV Live Timing bila kredensial diset) dengan fallback resmi publik **OpenF1 Historical API** (`src/f1_predictor/data/openf1_fallback.py`, ter-cache di `data/cache/openf1/`, gratis & tanpa autentikasi untuk sesi selesai sejak 2023). Selain itu, sesi hanya ditandai selesai di *incremental check* apabila `session_results` **dan** `laps` valid terisi.

### 3.2 Kolom Telemetri `DRS` Bernilai `None` (100% Kosong) di Era Active Aero 2026
- **Temuan:** Audit langsung terhadap `car_data` telemetri 2026 Round 1 Melbourne Race (2.461 sampel kecepatan >300 km/jam untuk pemenang #63 George Russell) mengonfirmasi bahwa kolom **`drs` bernilai `None` (100% null)**. Hal ini selaras dengan penghapusan DRS yang digantikan oleh **Active Aero (`Corner Mode` / `Straight Mode`)** dan **Overtake Mode** elektrik.
- **Implikasi:** Pipeline feature engineering tidak boleh bergantung pada kolom `DRS`; sinyal efisiensi aero & deployment hybrid diukur melalui rasio kecepatan (`speed_st`, `speed_i1`, `speed_i2`) dan normalisasi waktu sektor/lap dalam sesi.

### 3.3 Perbedaan Kanal Speed Trap & Posisi per Lap antara Fast-F1 Live Timing vs OpenF1
- **Temuan:** Pada jalur fallback OpenF1, `speed_i1` (93,6% terisi), `speed_i2` (99,3%), dan `speed_st` (98,2%) tersedia lengkap, tetapi **`speed_fl` (100% null)** dan **`laps.position` (100% null)** tidak diekspos oleh endpoint `/laps` OpenF1 (sedangkan Fast-F1 Live Timing terautentikasi menyediakannya).
- **Implikasi:** Fitur speed di Sprint 2 harus memprioritaskan `speed_st`, `speed_i1`, dan `speed_i2` serta memperlakukan `speed_fl` secara opsional agar 100% kompatibel lintas backend.

### 3.4 Anomali Metadata Kalender Upstream Fast-F1 (Round 16 Bahrain GP)
- **Temuan:** Jadwal resmi Fast-F1 untuk musim 2026 mencatat `Location = 'Kuala Lumpur'` untuk **Round 16 — Bahrain Grand Prix** (seharusnya `Sakhir`).
- **Implikasi:** Join metadata sirkuit ke `data/external/circuits.csv` wajib menggunakan **`event_name`** (atau `circuit_key` terstandar), bukan kolom `location` mentah dari Fast-F1! Seluruh 23 event 2026 berhasil terpetakan 100% ke `circuits.csv` (`unmatched = set()`).

### 3.5 Pembalap *Unclassified* di Qualifying & Kompon Ban Hilang (0,2%)
- Pada R1 `Q`, 3 dari 22 pembalap tidak mencatat waktu Q1 (termasuk yang mengalami insiden/masalah teknis → `position = NaN`, `q1_sec = NaN`). Pada R2 `SQ`, 1 pembalap tidak mencatat waktu SQ1.
- Sebanyak 10 dari 5.220 lap (`0,2%`) memiliki `compound = <NA>` / `tyre_life = NaN` (lap pembuka / DNF lap 1 tanpa catatan stint); seluruhnya otomatis tersaring saat mengambil lap bersih (`is_accurate == True`).

---

## 4. Visualisasi Diagnostik Sampel 2026

![2026 Sample Ingestion & Constructor Pace Audit](figures/2026_audit_summary.png)

- **Panel Kiri:** Menunjukkan perbedaan struktural **Normal Weekend** (`FP1–FP3, Q, R` — total 2.775 lap di Melbourne) vs **Sprint Weekend** (`FP1, SQ, S, Q, R` — total 2.445 lap di Shanghai) serta proporsi *clean green-flag laps* (`is_accurate`) yang konsisten tinggi pada sesi Race/Sprint (74%–86%).
- **Panel Kanan:** Menunjukkan hierarki awal konstruktor era regulasi baru 2026 pada 11 tim (22 mobil), dengan Mercedes & Ferrari memimpin di kedua akhir pekan awal, memperlihatkan validitas metrik *within-session clean pace gap %* yang siap dipakai sebagai input observasi **Dynamic Bayesian State-Space Rating** di Sprint 2.
