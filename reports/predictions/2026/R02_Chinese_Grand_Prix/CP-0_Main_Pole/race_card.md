# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Sesi / Target:** `CP-0_main_pole` (CP-0: Main Pole Position)
- **Model Aktif:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `71.9%`

## Ringkasan Analisis

Sebelum mobil turun ke lintasan di Shanghai, proyeksi awal main pole position mengarah ke Russell (Mercedes) di angka 31.8%. Dua rival terdekatnya, Verstappen (Red Bull Racing, 28.1%) dan Antonelli (Mercedes, 11.9%), membentuk kelompok tiga besar yang menyumbang 71.9% total peluang akhir pekan ini.

Dari sisi taktik pit wall (56 lap, pit loss sekitar 24.5 detik), acuan tercepat adalah 2-Stop: M -> H -> H dengan jendela pit Lap 11-15 & 32-36. Tingginya degradasi membuat 2-stop lebih cepat 2.0 detik daripada memaksakan 1-stop. Dengan peluang Safety Car atau VSC historis 50%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Pandangan empat famili model relatif selaras. Variasi terbesar ada pada Verstappen (Red Bull Racing) di kisaran 15.6% hingga 40.5%. Kesepakatan paling rapat tercatat pada Piastri (McLaren) dengan sebaran hanya 2.1% sampai 8.9%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | - | 31.8% | 3.14x | 34.8% | 23.0% | 33.6% | 25.1% |
| 2 | Verstappen (VER) | Red Bull Racing | - | 28.1% | 3.56x | 40.5% | 38.2% | 15.6% | 20.6% |
| 3 | Antonelli (ANT) | Mercedes | - | 11.9% | 8.37x | 11.8% | 6.9% | 19.2% | 8.6% |
| 4 | Leclerc (LEC) | Ferrari | - | 9.6% | 10.37x | 3.8% | 10.3% | 9.1% | 16.4% |
| 5 | Norris (NOR) | McLaren | - | 8.1% | 12.31x | 3.0% | 10.9% | 6.9% | 14.0% |
| 6 | Piastri (PIA) | McLaren | - | 4.8% | 20.65x | 2.1% | 4.8% | 4.5% | 8.9% |
| 7 | Hadjar (HAD) | Red Bull Racing | - | 1.8% | 56.51x | 1.9% | 0.9% | 2.2% | 2.0% |
| 8 | Hamilton (HAM) | Ferrari | - | 1.6% | 62.65x | 1.4% | 2.4% | 1.1% | 1.8% |
| 9 | Lindblad (LIN) | Racing Bulls | - | 0.4% | 239.09x | 0.3% | 0.6% | 0.5% | 0.4% |
| 10 | Hulkenberg (HUL) | Audi | - | 0.3% | 372.96x | 0.1% | 0.2% | 0.4% | 0.6% |

## Strategi Pit Stop & Proyeksi Race Pace

Pada suhu aspal 33.0 C, ban Medium terdegradasi sekitar 0.115 detik/lap dan Hard sekitar 0.057 detik/lap. Pola 2-Stop: M -> H -> H (Lap 11-15 & 32-36) menjadi acuan tercepat, dengan Leclerc memiliki profil keawetan ban paling kuat di kelompok depan. Dari data pit stop historis, kru Mercedes mencatat eksekusi paling efisien (-0.11 detik vs median grid), memberi margin penting bila terjadi adu undercut.

- **Jarak Lomba:** 56 lap (5.451 km) | **Pit Loss:** 24.5 dtk (SC: 14.2 dtk) | **Potensi SC/VSC:** 50%

| Peringkat | Strategi | Pit Window | Selisih Waktu | Penghematan SC |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 2-Stop: M -> H -> H | Lap 11-15 & 32-36 | Acuan | 8.2 dtk |
| 2 | 1-Stop: H -> M | Lap 34-37 | +2.0 dtk | 5.7 dtk |
| 3 | 1-Stop: M -> H | Lap 19-22 | +2.3 dtk | 5.7 dtk |
| 4 | 1-Stop: S -> H | Lap 17-21 | +2.5 dtk | 5.7 dtk |

## Proyeksi Waktu Lap Kualifikasi (Top-5)

| Pos | Pembalap | Konstruktor | Estimasi Lap | Rentang P10-P90 | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | 1:31.671 | 1:29.930 - 1:33.412 | +0.000s |
| 2 | Russell (RUS) | Mercedes | 1:31.702 | 1:29.962 - 1:33.441 | +0.031s |
| 3 | Antonelli (ANT) | Mercedes | 1:31.921 | 1:30.182 - 1:33.660 | +0.250s |
| 4 | Leclerc (LEC) | Ferrari | 1:32.147 | 1:30.413 - 1:33.881 | +0.476s |
| 5 | Norris (NOR) | McLaren | 1:32.201 | 1:30.466 - 1:33.935 | +0.530s |

## Faktor Penentu Kinerja (Top-3 Kandidat)

Keunggulan Russell paling banyak dibangun oleh Combined Quali Rating (Z-Score) (+0.65) dan Recent Quali Form (5-Race EWMA) (+0.61). Titik rentan utama Russell ada pada Combined Race Rating (Z-Score) (-0.14). Di sisi lawan, Verstappen tetap menekan lewat Combined Quali Rating (Z-Score) (+0.59) serta Recent Quali Form (5-Race EWMA) (+0.58), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Russell (RUS, Mercedes, 31.8%). Pendorong: Combined Quali Rating (Z-Score) (+0.65), Recent Quali Form (5-Race EWMA) (+0.61), Quali Pace Rating vs Leader (+0.42). Penahan: Combined Race Rating (Z-Score) (-0.14), Driver Race Skill vs Leader (-0.04).
2. Verstappen (VER, Red Bull Racing, 28.1%). Pendorong: Combined Quali Rating (Z-Score) (+0.59), Recent Quali Form (5-Race EWMA) (+0.58), Quali Pace Rating vs Leader (+0.51). Penahan: Driver Circuit Affinity (EB) (-0.20), Combined Race Rating (Z-Score) (-0.15).
3. Antonelli (ANT, Mercedes, 11.9%). Pendorong: Combined Quali Rating (Z-Score) (+0.66), Race Pace Rating vs Leader (+0.40), Quali Pace Rating vs Leader (+0.38). Penahan: Combined Race Rating (Z-Score) (-0.09), Recent Quali Form (5-Race EWMA) (-0.07).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); EB: Empirical Bayes (estimasi probabilitas yang distabilkan terhadap prior historis).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
