# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Sesi / Target:** `CP-Q_main_pole` (CP-Q: Main Pole Position)
- **Model Aktif:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `83.4%`

## Ringkasan Analisis

Russell (Mercedes) memegang kendali dalam perburuan main pole position di Shanghai dengan peluang 59.6%, unggul 41.4 poin dari Antonelli (Mercedes, 18.2%). Catatan waktu pole diproyeksikan berada di kisaran 1:31.275. Kecepatan satu lap pada sesi latihan membuat Mercedes berada di posisi paling siap menuju babak penentuan grid.

Dari sisi taktik pit wall (56 lap, pit loss sekitar 24.5 detik), acuan tercepat adalah 1-Stop: S -> H dengan jendela pit Lap 19-23. Opsi 1-stop lebih hemat 7.3 detik dibanding 2-stop tercepat pada kondisi kering normal. Dengan peluang Safety Car atau VSC historis 50%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Pandangan empat famili model relatif selaras. Variasi terbesar ada pada Russell (Mercedes) di kisaran 43.5% hingga 65.8%. Kesepakatan paling rapat tercatat pada Piastri (McLaren) dengan sebaran hanya 2.6% sampai 5.8%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | - | 59.6% | 1.68x | 65.8% | 43.5% | 60.0% | 50.7% |
| 2 | Antonelli (ANT) | Mercedes | - | 18.2% | 5.50x | 18.9% | 10.7% | 22.2% | 16.1% |
| 3 | Verstappen (VER) | Red Bull Racing | - | 5.7% | 17.70x | 3.1% | 12.2% | 4.6% | 6.2% |
| 4 | Norris (NOR) | McLaren | - | 5.3% | 18.82x | 4.1% | 12.3% | 2.5% | 8.8% |
| 5 | Leclerc (LEC) | Ferrari | - | 4.4% | 22.78x | 2.4% | 10.9% | 2.6% | 7.5% |
| 6 | Piastri (PIA) | McLaren | - | 3.8% | 26.42x | 2.8% | 5.6% | 2.6% | 5.8% |
| 7 | Hamilton (HAM) | Ferrari | - | 1.7% | 58.21x | 2.4% | 3.6% | 0.6% | 2.0% |
| 8 | Hadjar (HAD) | Red Bull Racing | - | 0.5% | 196.28x | 0.2% | 0.3% | 1.3% | 0.6% |
| 9 | Bearman (BEA) | Haas F1 Team | - | 0.1% | 811.68x | 0.0% | 0.1% | 0.2% | 0.3% |
| 10 | Lawson (LAW) | Racing Bulls | - | 0.1% | 819.18x | 0.0% | 0.1% | 0.2% | 0.3% |

## Strategi Pit Stop & Proyeksi Race Pace

Pada suhu aspal 14.0 C, ban Medium terdegradasi sekitar 0.093 detik/lap dan Hard sekitar 0.049 detik/lap. Pola 1-Stop: S -> H (Lap 19-23) menjadi acuan tercepat, dengan Russell memiliki profil keawetan ban paling kuat di kelompok depan. Dari data pit stop historis, kru Mercedes mencatat eksekusi paling efisien (-0.11 detik vs median grid), memberi margin penting bila terjadi adu undercut.

- **Jarak Lomba:** 56 lap (5.451 km) | **Pit Loss:** 24.5 dtk (SC: 14.2 dtk) | **Potensi SC/VSC:** 50%

| Peringkat | Strategi | Pit Window | Selisih Waktu | Penghematan SC |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 1-Stop: S -> H | Lap 19-23 | Acuan | 5.7 dtk |
| 2 | 2-Stop: S -> M -> H | Lap 16-19 & 30-34 | +7.3 dtk | 8.2 dtk |
| 3 | 2-Stop: S -> M -> M | Lap 18-21 & 36-40 | +12.9 dtk | 8.2 dtk |
| 4 | 1-Stop: H -> M | Lap 33-37 | +14.7 dtk | 5.7 dtk |

## Proyeksi Waktu Lap Kualifikasi (Top-5)

| Pos | Pembalap | Konstruktor | Estimasi Lap | Rentang P10-P90 | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | 1:31.275 | 1:30.259 - 1:32.290 | +0.000s |
| 2 | Antonelli (ANT) | Mercedes | 1:31.536 | 1:30.521 - 1:32.551 | +0.262s |
| 3 | Norris (NOR) | McLaren | 1:31.847 | 1:30.841 - 1:32.854 | +0.573s |
| 4 | Hamilton (HAM) | Ferrari | 1:31.918 | 1:30.911 - 1:32.925 | +0.643s |
| 5 | Piastri (PIA) | McLaren | 1:31.925 | 1:30.918 - 1:32.931 | +0.650s |

## Faktor Penentu Kinerja (Top-3 Kandidat)

Keunggulan Russell paling banyak dibangun oleh Combined Quali Rating (Z-Score) (+0.60) dan Recent Quali Form (5-Race EWMA) (+0.56). Titik rentan utama Russell ada pada Combined Race Rating (Z-Score) (-0.07). Di sisi lawan, Antonelli tetap menekan lewat Combined Quali Rating (Z-Score) (+0.54) serta FP Quali-Sim Pace (Z-Score) (+0.43), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Russell (RUS, Mercedes, 59.6%). Pendorong: Combined Quali Rating (Z-Score) (+0.60), Recent Quali Form (5-Race EWMA) (+0.56), FP Quali-Sim Pace (Z-Score) (+0.42). Penahan: Combined Race Rating (Z-Score) (-0.07), Straight-to-Corner Balance (Z-Score) (-0.06).
2. Antonelli (ANT, Mercedes, 18.2%). Pendorong: Combined Quali Rating (Z-Score) (+0.54), FP Quali-Sim Pace (Z-Score) (+0.43), Combined Race Pace Rating (+0.42). Penahan: Recent Quali Form (5-Race EWMA) (-0.16), Driver Race Skill Rating (-0.08).
3. Verstappen (VER, Red Bull Racing, 5.7%). Pendorong: Combined Quali Rating (Z-Score) (+0.53), Recent Quali Form (5-Race EWMA) (+0.44), Combined Race Pace Rating (+0.33). Penahan: FP Quali-Sim Pace Gap (%) (-0.21), FP Quali-Sim Pace (Z-Score) (-0.19).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
