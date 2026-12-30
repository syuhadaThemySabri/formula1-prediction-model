# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Sesi / Target:** `CP-0_main_win` (CP-0: Main Race Winner)
- **Model Aktif:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `65.9%`

## Ringkasan Analisis

Sebelum mobil turun ke lintasan di Shanghai, proyeksi awal main race winner mengarah ke Verstappen (Red Bull Racing) di angka 24.2%. Dua rival terdekatnya, Russell (Mercedes, 21.7%) dan Leclerc (Ferrari, 20.0%), membentuk kelompok tiga besar yang menyumbang 65.9% total peluang akhir pekan ini.

Dari sisi taktik pit wall (56 lap, pit loss sekitar 24.5 detik), acuan tercepat adalah 2-Stop: M -> H -> H dengan jendela pit Lap 11-15 & 32-36. Tingginya degradasi membuat 2-stop lebih cepat 2.0 detik daripada memaksakan 1-stop. Dengan peluang Safety Car atau VSC historis 50%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Perbedaan pembacaan terbesar terjadi pada Verstappen (Red Bull Racing), dengan rentang estimasi 17.0% sampai 49.2%. Lebarnya rentang ini menandakan bobot faktor posisi start dan sinyal latihan bebas saling tarik-menarik dibanding tren balapan historis. Kesepakatan paling rapat tercatat pada Norris (McLaren) dengan sebaran hanya 10.3% sampai 15.4%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | - | 24.2% | 4.14x | 17.5% | 49.2% | 17.0% | 22.3% |
| 2 | Russell (RUS) | Mercedes | - | 21.7% | 4.61x | 18.3% | 19.1% | 19.0% | 26.4% |
| 3 | Leclerc (LEC) | Ferrari | - | 20.0% | 5.01x | 30.6% | 8.8% | 17.3% | 15.4% |
| 4 | Norris (NOR) | McLaren | - | 14.8% | 6.77x | 14.5% | 10.3% | 15.4% | 13.6% |
| 5 | Antonelli (ANT) | Mercedes | - | 10.3% | 9.68x | 6.5% | 4.9% | 18.0% | 18.2% |
| 6 | Piastri (PIA) | McLaren | - | 5.5% | 18.11x | 7.5% | 3.9% | 5.2% | 2.4% |
| 7 | Hamilton (HAM) | Ferrari | - | 2.3% | 43.66x | 4.8% | 1.9% | 1.3% | 0.5% |
| 8 | Hadjar (HAD) | Red Bull Racing | - | 0.4% | 263.39x | 0.1% | 0.5% | 0.8% | 0.3% |
| 9 | Bortoleto (BOR) | Audi | - | 0.2% | 552.38x | 0.1% | 0.2% | 0.4% | 0.1% |
| 10 | Lindblad (LIN) | Racing Bulls | - | 0.2% | 644.44x | 0.0% | 0.4% | 0.4% | 0.2% |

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

Keunggulan Verstappen paling banyak dibangun oleh Race Pace Rating vs Leader (+0.87) dan Combined Quali Rating (Z-Score) (+0.52). Titik rentan utama Verstappen ada pada Driver Experience (Career Starts) (-0.11). Di sisi lawan, Russell tetap menekan lewat Race Pace Rating vs Leader (+0.88) serta Recent Quali Form (5-Race EWMA) (+0.52), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Verstappen (VER, Red Bull Racing, 24.2%). Pendorong: Race Pace Rating vs Leader (+0.87), Combined Quali Rating (Z-Score) (+0.52), Recent Quali Form (5-Race EWMA) (+0.49). Penahan: Driver Experience (Career Starts) (-0.11), Combined Quali Uncertainty (sigma) (-0.05).
2. Russell (RUS, Mercedes, 21.7%). Pendorong: Race Pace Rating vs Leader (+0.88), Recent Quali Form (5-Race EWMA) (+0.52), Combined Quali Rating (Z-Score) (+0.48). Penahan: Driver Experience (Career Starts) (-0.10), Driver Quali Skill vs Leader (-0.04).
3. Leclerc (LEC, Ferrari, 20.0%). Pendorong: Race Pace Rating vs Leader (+1.18), Recent Quali Form (5-Race EWMA) (+0.51), Combined Quali Rating (Z-Score) (+0.50). Penahan: Driver Experience (Career Starts) (-0.11), Driver Quali Skill vs Leader (-0.09).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); sigma: Ketidakpastian epistemik prior (semakin besar nilainya, semakin besar ruang pembaruan dari data sesi baru).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
