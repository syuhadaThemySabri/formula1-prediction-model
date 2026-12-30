# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Sesi / Target:** `CP-R_main_win` (CP-R: Main Race Winner)
- **Model Aktif:** `Causal-Ensemble (5-Model + Strategy)` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `90.9%`

## Ringkasan Analisis

Antonelli (Mercedes) memulai balapan di Shanghai dari start P1 sebagai unggulan utama dengan peluang 55.4%. Ancaman terdekat datang dari rekan setimnya Russell (25.6%) yang mengawali lomba dari P2, sedangkan Leclerc (Ferrari, 9.9%) menjadi penantang utama berikutnya apabila ritme balapan atau insiden di lintasan mengubah jalannya lomba.

Dari sisi taktik pit wall (56 lap, pit loss sekitar 24.5 detik), acuan tercepat adalah 1-Stop: S -> H dengan jendela pit Lap 19-23. Opsi 1-stop lebih hemat 4.2 detik dibanding 2-stop tercepat pada kondisi kering normal. Dengan peluang Safety Car atau VSC historis 50%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Perbedaan pembacaan terbesar terjadi pada Antonelli (Mercedes), dengan rentang estimasi 14.9% sampai 78.3%. Lebarnya rentang ini menandakan bobot faktor posisi start dan sinyal latihan bebas saling tarik-menarik dibanding tren balapan historis. Kesepakatan paling rapat tercatat pada Piastri (McLaren) dengan sebaran hanya 0.7% sampai 7.6%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Antonelli (ANT) | Mercedes | P1 | 55.4% | 1.81x | 42.0% | 14.9% | 78.3% | 29.7% |
| 2 | Russell (RUS) | Mercedes | P2 | 25.6% | 3.91x | 28.0% | 37.6% | 6.8% | 22.2% |
| 3 | Leclerc (LEC) | Ferrari | P4 | 9.9% | 10.08x | 9.5% | 12.3% | 8.0% | 19.8% |
| 4 | Hamilton (HAM) | Ferrari | P3 | 2.9% | 34.04x | 12.3% | 3.6% | 2.8% | 5.9% |
| 5 | Norris (NOR) | McLaren | P6 | 2.7% | 36.49x | 2.6% | 10.4% | 1.0% | 10.3% |
| 6 | Piastri (PIA) | McLaren | P5 | 1.6% | 61.79x | 4.1% | 5.2% | 0.7% | 7.6% |
| 7 | Verstappen (VER) | Red Bull Racing | P8 | 1.6% | 62.66x | 0.8% | 15.6% | 1.6% | 3.4% |
| 8 | Hadjar (HAD) | Red Bull Racing | P9 | 0.0% | 2101.02x | 0.2% | 0.1% | 0.1% | 0.2% |
| 9 | Gasly (GAS) | Alpine | P7 | 0.0% | 2550.73x | 0.3% | 0.0% | 0.1% | 0.1% |
| 10 | Bearman (BEA) | Haas F1 Team | P10 | 0.0% | 4517.19x | 0.1% | 0.1% | 0.1% | 0.1% |

## Strategi Pit Stop & Proyeksi Race Pace

Pada suhu aspal 31.2 C, ban Medium terdegradasi sekitar 0.108 detik/lap dan Hard sekitar 0.056 detik/lap. Pola 1-Stop: S -> H (Lap 19-23) menjadi acuan tercepat, dengan Russell memiliki profil keawetan ban paling kuat di kelompok depan. Dari data pit stop historis, kru Mercedes mencatat eksekusi paling efisien (-0.11 detik vs median grid), memberi margin penting bila terjadi adu undercut.

- **Jarak Lomba:** 56 lap (5.451 km) | **Pit Loss:** 24.5 dtk (SC: 14.2 dtk) | **Potensi SC/VSC:** 50%

| Peringkat | Strategi | Pit Window | Selisih Waktu | Penghematan SC |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 1-Stop: S -> H | Lap 19-23 | Acuan | 5.7 dtk |
| 2 | 2-Stop: S -> M -> H | Lap 15-19 & 30-34 | +4.2 dtk | 8.2 dtk |
| 3 | 2-Stop: S -> M -> M | Lap 18-21 & 36-40 | +12.0 dtk | 8.2 dtk |
| 4 | 2-Stop: M -> H -> H | Lap 11-15 & 32-38 | +12.2 dtk | 8.2 dtk |

## Proyeksi Waktu Lap Kualifikasi (Top-5)

| Pos | Pembalap | Konstruktor | Estimasi Lap | Rentang P10-P90 | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Antonelli (ANT) | Mercedes | 1:31.275 | 1:30.259 - 1:32.290 | +0.000s |
| 2 | Russell (RUS) | Mercedes | 1:31.328 | 1:30.313 - 1:32.343 | +0.053s |
| 3 | Leclerc (LEC) | Ferrari | 1:31.584 | 1:30.577 - 1:32.591 | +0.309s |
| 4 | Hamilton (HAM) | Ferrari | 1:31.654 | 1:30.647 - 1:32.661 | +0.379s |
| 5 | Piastri (PIA) | McLaren | 1:31.705 | 1:30.698 - 1:32.712 | +0.430s |

## Faktor Penentu Kinerja (Top-3 Kandidat)

Keunggulan Antonelli paling banyak dibangun oleh FP Quali-Sim Pace Gap (%) (+0.91) dan Grid x Circuit Overtaking Difficulty (+0.65). Titik rentan utama Antonelli ada pada Driver Quali Skill vs Leader (-0.05). Di sisi lawan, Russell tetap menekan lewat Grid x Circuit Overtaking Difficulty (+0.41) serta Starting Grid Position (+0.40), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Antonelli (ANT, Mercedes, 55.4%). Pendorong: FP Quali-Sim Pace Gap (%) (+0.91), Grid x Circuit Overtaking Difficulty (+0.65), FP Quali-Sim Pace (Z-Score) (+0.65). Penahan: Driver Quali Skill vs Leader (-0.05), Combined Race Rating (Z-Score) (-0.04).
2. Russell (RUS, Mercedes, 25.6%). Pendorong: Grid x Circuit Overtaking Difficulty (+0.41), Starting Grid Position (+0.40), Starting Grid Offset from Pole (+0.37). Penahan: FP Quali-Sim Delta vs Teammate (%) (-0.26), Driver Quali Skill vs Leader (-0.09).
3. Leclerc (LEC, Ferrari, 9.9%). Pendorong: Race Pace Rating vs Leader (+0.52), Recent Quali Form (5-Race EWMA) (+0.38), FP Quali-Sim Pace (Z-Score) (+0.31). Penahan: FP Long-Run Race Pace Gap (%) (-0.10), Straight-Line Speed Trap (Z-Score) (-0.08).

*Keterangan singkatan: FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; Quali: Qualifying (sesi kualifikasi penentuan posisi start); EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
