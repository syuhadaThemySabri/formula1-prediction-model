# Laporan Prediksi F1: 2027 Round 1 (Australian Grand Prix)

- **Sesi / Target:** `CP-0_main_win` (CP-0: Main Race Winner)
- **Model Aktif:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `conventional` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `65.4%`

## Ringkasan Analisis

Menjelang seri Melbourne 2027, Verstappen (Red Bull Racing) masuk sebagai acuan awal untuk main race winner dengan peluang 36.6%. Penyesuaian unit tenaga 2027 memperlebar ruang ketidakpastian sebelum sesi latihan bebas pertama dimulai, sehingga Antonelli (Mercedes, 19.6%) dan Russell (Mercedes, 9.1%) tetap berada dalam jarak serang yang realistis.

Dari sisi taktik pit wall (58 lap, pit loss sekitar 21.4 detik), acuan tercepat adalah 1-Stop: H -> M dengan jendela pit Lap 33-37. Opsi 1-stop lebih hemat 4.6 detik dibanding 2-stop tercepat pada kondisi kering normal. Dengan peluang Safety Car atau VSC historis 80%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Perbedaan pembacaan terbesar terjadi pada Verstappen (Red Bull Racing), dengan rentang estimasi 22.1% sampai 53.4%. Lebarnya rentang ini menandakan bobot faktor posisi start dan sinyal latihan bebas saling tarik-menarik dibanding tren balapan historis. Kesepakatan paling rapat tercatat pada Leclerc (Ferrari) dengan sebaran hanya 4.7% sampai 8.6%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | - | 36.6% | 2.73x | 53.4% | 34.4% | 25.4% | 22.1% |
| 2 | Antonelli (ANT) | Mercedes | - | 19.6% | 5.09x | 16.2% | 15.8% | 26.4% | 19.5% |
| 3 | Russell (RUS) | Mercedes | - | 9.1% | 10.99x | 5.1% | 8.0% | 10.9% | 15.0% |
| 4 | Norris (NOR) | McLaren | - | 8.9% | 11.23x | 5.2% | 13.3% | 8.3% | 10.4% |
| 5 | Leclerc (LEC) | Ferrari | - | 7.0% | 14.27x | 8.6% | 5.3% | 4.8% | 4.7% |
| 6 | Hadjar (HAD) | Red Bull Racing | - | 5.9% | 16.83x | 3.5% | 5.5% | 5.8% | 8.9% |
| 7 | Piastri (PIA) | McLaren | - | 5.3% | 18.93x | 3.0% | 6.8% | 3.5% | 8.0% |
| 8 | Hamilton (HAM) | Ferrari | - | 4.2% | 23.99x | 4.4% | 4.7% | 2.4% | 2.6% |
| 9 | Gasly (GAS) | Alpine | - | 0.7% | 143.95x | 0.2% | 1.0% | 0.9% | 2.0% |
| 10 | Lawson (LAW) | Racing Bulls | - | 0.5% | 197.31x | 0.1% | 1.2% | 0.9% | 1.5% |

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

Keunggulan Verstappen paling banyak dibangun oleh Race Pace Rating vs Leader (+1.42) dan Recent Quali Form (5-Race EWMA) (+0.48). Titik rentan utama Verstappen ada pada Combined Quali Rating (Z-Score) (-0.17). Di sisi lawan, Antonelli tetap menekan lewat Race Pace Rating vs Leader (+1.07) serta Recent Quali Form (5-Race EWMA) (+0.56), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Verstappen (VER, Red Bull Racing, 36.6%). Pendorong: Race Pace Rating vs Leader (+1.42), Recent Quali Form (5-Race EWMA) (+0.48), Quali Pace Rating vs Leader (+0.27). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.11).
2. Antonelli (ANT, Mercedes, 19.6%). Pendorong: Race Pace Rating vs Leader (+1.07), Recent Quali Form (5-Race EWMA) (+0.56), Quali Pace Rating vs Leader (+0.19). Penahan: Combined Quali Rating (Z-Score) (-0.13), Combined Race Rating (Z-Score) (-0.09).
3. Russell (RUS, Mercedes, 9.1%). Pendorong: Recent Quali Form (5-Race EWMA) (+0.64), Quali Pace Rating vs Leader (+0.22), Race Pace Rating vs Leader (+0.18). Penahan: Combined Quali Rating (Z-Score) (-0.18), Combined Race Rating (Z-Score) (-0.07).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama.*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
