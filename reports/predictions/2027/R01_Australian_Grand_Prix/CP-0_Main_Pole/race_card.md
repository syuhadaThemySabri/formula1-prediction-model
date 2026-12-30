# Laporan Prediksi F1: 2027 Round 1 (Australian Grand Prix)

- **Sesi / Target:** `CP-0_main_pole` (CP-0: Main Pole Position)
- **Model Aktif:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `conventional` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `57.9%`

## Ringkasan Analisis

Menjelang seri Melbourne 2027, Verstappen (Red Bull Racing) masuk sebagai acuan awal untuk main pole position dengan peluang 22.6%. Penyesuaian unit tenaga 2027 memperlebar ruang ketidakpastian sebelum sesi latihan bebas pertama dimulai, sehingga Russell (Mercedes, 18.0%) dan Antonelli (Mercedes, 17.2%) tetap berada dalam jarak serang yang realistis.

Dari sisi taktik pit wall (58 lap, pit loss sekitar 21.4 detik), acuan tercepat adalah 1-Stop: H -> M dengan jendela pit Lap 33-37. Opsi 1-stop lebih hemat 4.6 detik dibanding 2-stop tercepat pada kondisi kering normal. Dengan peluang Safety Car atau VSC historis 80%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Pandangan empat famili model relatif selaras. Variasi terbesar ada pada Russell (Mercedes) di kisaran 10.5% hingga 22.3%. Kesepakatan paling rapat tercatat pada Leclerc (Ferrari) dengan sebaran hanya 4.4% sampai 6.5%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | - | 22.6% | 4.42x | 22.9% | 26.9% | 18.6% | 18.7% |
| 2 | Russell (RUS) | Mercedes | - | 18.0% | 5.54x | 17.9% | 10.5% | 19.0% | 22.3% |
| 3 | Antonelli (ANT) | Mercedes | - | 17.2% | 5.80x | 17.2% | 15.7% | 20.4% | 12.4% |
| 4 | Norris (NOR) | McLaren | - | 11.5% | 8.72x | 12.4% | 12.9% | 10.7% | 8.6% |
| 5 | Hadjar (HAD) | Red Bull Racing | - | 9.2% | 10.92x | 10.8% | 6.3% | 7.9% | 11.1% |
| 6 | Leclerc (LEC) | Ferrari | - | 5.7% | 17.63x | 4.4% | 6.3% | 5.0% | 6.5% |
| 7 | Piastri (PIA) | McLaren | - | 5.4% | 18.40x | 6.5% | 7.1% | 3.1% | 6.2% |
| 8 | Hamilton (HAM) | Ferrari | - | 3.4% | 29.12x | 3.7% | 4.9% | 2.5% | 3.1% |
| 9 | Gasly (GAS) | Alpine | - | 1.6% | 63.72x | 0.9% | 1.5% | 1.2% | 3.4% |
| 10 | Lawson (LAW) | Racing Bulls | - | 1.0% | 103.13x | 1.1% | 1.7% | 0.7% | 0.8% |

## Strategi Pit Stop & Proyeksi Race Pace

Pada suhu aspal 33.0 C, ban Medium terdegradasi sekitar 0.062 detik/lap dan Hard sekitar 0.031 detik/lap. Pola 1-Stop: H -> M (Lap 33-37) menjadi acuan tercepat, dengan Verstappen memiliki profil keawetan ban paling kuat di kelompok depan. Kecepatan kru pit di papan atas berimbang, sehingga waktu masuk pit lebih ditentukan oleh celah lalu lintas di lintasan.

- **Jarak Lomba:** 58 lap (5.278 km) | **Pit Loss:** 21.4 dtk (SC: 12.4 dtk) | **Potensi SC/VSC:** 80%

| Peringkat | Strategi | Pit Window | Selisih Waktu | Penghematan SC |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 1-Stop: H -> M | Lap 33-37 | Acuan | 4.9 dtk |
| 2 | 1-Stop: M -> H | Lap 21-25 | +0.3 dtk | 4.9 dtk |
| 3 | 2-Stop: M -> H -> H | Lap 13-17 & 34-39 | +4.6 dtk | 7.2 dtk |
| 4 | 2-Stop: M -> H -> M | Lap 15-19 & 40-44 | +5.3 dtk | 7.2 dtk |

## Proyeksi Waktu Lap Kualifikasi (Top-5)

| Pos | Pembalap | Konstruktor | Estimasi Lap | Rentang P10-P90 | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | 1:17.155 | 1:15.412 - 1:18.898 | +0.000s |
| 2 | Russell (RUS) | Mercedes | 1:17.197 | 1:15.454 - 1:18.939 | +0.042s |
| 3 | Antonelli (ANT) | Mercedes | 1:17.203 | 1:15.461 - 1:18.946 | +0.048s |
| 4 | Norris (NOR) | McLaren | 1:17.260 | 1:15.517 - 1:19.003 | +0.105s |
| 5 | Hadjar (HAD) | Red Bull Racing | 1:17.283 | 1:15.540 - 1:19.026 | +0.128s |

## Faktor Penentu Kinerja (Top-3 Kandidat)

Keunggulan Verstappen paling banyak dibangun oleh Quali Pace Rating vs Leader (+0.58) dan Recent Quali Form (5-Race EWMA) (+0.56). Titik rentan utama Verstappen ada pada Combined Quali Rating (Z-Score) (-0.17). Di sisi lawan, Russell tetap menekan lewat Recent Quali Form (5-Race EWMA) (+0.62) serta Quali Pace Rating vs Leader (+0.48), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Verstappen (VER, Red Bull Racing, 22.6%). Pendorong: Quali Pace Rating vs Leader (+0.58), Recent Quali Form (5-Race EWMA) (+0.56), Race Pace Rating vs Leader (+0.41). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.10).
2. Russell (RUS, Mercedes, 18.0%). Pendorong: Recent Quali Form (5-Race EWMA) (+0.62), Quali Pace Rating vs Leader (+0.48), Recent Quali Form (3-Race EWMA) (+0.30). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.09).
3. Antonelli (ANT, Mercedes, 17.2%). Pendorong: Recent Quali Form (5-Race EWMA) (+0.61), Quali Pace Rating vs Leader (+0.46), Race Pace Rating vs Leader (+0.35). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.11).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama.*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
