# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Sesi / Target:** `CP-S2_sprint_win` (CP-S2: Sprint Race Winner)
- **Model Aktif:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `98.4%`

## Ringkasan Analisis

Russell (Mercedes) memulai balapan di Shanghai dari start SP1 sebagai unggulan utama dengan peluang 82.9%. Ancaman terdekat datang dari rekan setimnya Antonelli (9.3%) yang mengawali lomba dari SP2, sedangkan Norris (McLaren, 6.2%) menjadi penantang utama berikutnya apabila ritme balapan atau insiden di lintasan mengubah jalannya lomba.

Dari sisi taktik pit wall (56 lap, pit loss sekitar 24.5 detik), acuan tercepat adalah 1-Stop: S -> H dengan jendela pit Lap 18-21. Opsi 1-stop lebih hemat 3.0 detik dibanding 2-stop tercepat pada kondisi kering normal. Dengan peluang Safety Car atau VSC historis 50%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Perbedaan pembacaan terbesar terjadi pada Russell (Mercedes), dengan rentang estimasi 46.2% sampai 87.4%. Lebarnya rentang ini menandakan bobot faktor posisi start dan sinyal latihan bebas saling tarik-menarik dibanding tren balapan historis. Kesepakatan paling rapat tercatat pada Hamilton (Ferrari) dengan sebaran hanya 0.8% sampai 3.4%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | SP1 | 82.9% | 1.21x | 71.8% | 55.6% | 87.4% | 46.2% |
| 2 | Antonelli (ANT) | Mercedes | SP2 | 9.3% | 10.77x | 18.3% | 8.6% | 4.9% | 12.5% |
| 3 | Norris (NOR) | McLaren | SP3 | 6.2% | 16.01x | 7.2% | 10.1% | 4.5% | 19.3% |
| 4 | Hamilton (HAM) | Ferrari | SP4 | 0.7% | 135.51x | 1.8% | 1.3% | 0.8% | 3.4% |
| 5 | Piastri (PIA) | McLaren | SP5 | 0.4% | 236.47x | 0.6% | 3.0% | 0.2% | 4.9% |
| 6 | Leclerc (LEC) | Ferrari | SP6 | 0.3% | 333.19x | 0.3% | 3.4% | 0.6% | 3.8% |
| 7 | Verstappen (VER) | Red Bull Racing | SP8 | 0.1% | 703.00x | 0.0% | 17.8% | 0.9% | 8.1% |
| 8 | Gasly (GAS) | Alpine | SP7 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.0% | 0.2% |
| 9 | Bearman (BEA) | Haas F1 Team | SP9 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.0% | 0.2% |
| 10 | Hadjar (HAD) | Red Bull Racing | SP10 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.1% | 0.4% |

## Strategi Pit Stop & Proyeksi Race Pace

Pada suhu aspal 28.6 C, ban Medium terdegradasi sekitar 0.113 detik/lap dan Hard sekitar 0.055 detik/lap. Pola 1-Stop: S -> H (Lap 18-21) menjadi acuan tercepat, dengan Antonelli memiliki profil keawetan ban paling kuat di kelompok depan. Dari data pit stop historis, kru Mercedes mencatat eksekusi paling efisien (-0.11 detik vs median grid), memberi margin penting bila terjadi adu undercut.

- **Jarak Lomba:** 56 lap (5.451 km) | **Pit Loss:** 24.5 dtk (SC: 14.2 dtk) | **Potensi SC/VSC:** 50%

| Peringkat | Strategi | Pit Window | Selisih Waktu | Penghematan SC |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 1-Stop: S -> H | Lap 18-21 | Acuan | 5.7 dtk |
| 2 | 2-Stop: S -> M -> H | Lap 14-17 & 28-32 | +3.0 dtk | 8.2 dtk |
| 3 | 2-Stop: M -> H -> H | Lap 11-15 & 32-36 | +3.3 dtk | 8.2 dtk |
| 4 | 1-Stop: H -> M | Lap 34-37 | +4.6 dtk | 5.7 dtk |

## Proyeksi Waktu Lap Kualifikasi (Top-5)

| Pos | Pembalap | Konstruktor | Estimasi Lap | Rentang P10-P90 | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | 1:31.275 | 1:30.259 - 1:32.290 | +0.000s |
| 2 | Antonelli (ANT) | Mercedes | 1:31.536 | 1:30.521 - 1:32.551 | +0.262s |
| 3 | Norris (NOR) | McLaren | 1:31.847 | 1:30.841 - 1:32.854 | +0.573s |
| 4 | Hamilton (HAM) | Ferrari | 1:31.918 | 1:30.911 - 1:32.925 | +0.643s |
| 5 | Piastri (PIA) | McLaren | 1:31.925 | 1:30.918 - 1:32.931 | +0.650s |

## Faktor Penentu Kinerja (Top-3 Kandidat)

Keunggulan Russell paling banyak dibangun oleh Starting Grid Position (+1.11) dan FP Quali-Sim Pace (Z-Score) (+0.86). Titik rentan utama Russell ada pada FP Long-Run Pace (Z-Score) (-0.10). Di sisi lawan, Antonelli tetap menekan lewat Starting Grid Position (+0.85) serta FP Quali-Sim Pace (Z-Score) (+0.75), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Russell (RUS, Mercedes, 82.9%). Pendorong: Starting Grid Position (+1.11), FP Quali-Sim Pace (Z-Score) (+0.86), FP Quali-Sim Gap vs Leader (%) (+0.61). Penahan: FP Long-Run Pace (Z-Score) (-0.10), Tyre Degradation Slope (s/lap) (-0.07).
2. Antonelli (ANT, Mercedes, 9.3%). Pendorong: Starting Grid Position (+0.85), FP Quali-Sim Pace (Z-Score) (+0.75), Grid x Circuit Overtaking Difficulty (+0.46). Penahan: FP Quali-Sim Delta vs Teammate (%) (-0.29), FP Long-Run Pace (Z-Score) (-0.11).
3. Norris (NOR, McLaren, 6.2%). Pendorong: Starting Grid Position (+0.70), Grid x Circuit Overtaking Difficulty (+0.52), FP Quali-Sim Pace (Z-Score) (+0.47). Penahan: FP Quali-Sim Pace Gap (%) (-0.09), Driver Quali Skill vs Leader (-0.06).

*Keterangan singkatan: FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; Quali: Qualifying (sesi kualifikasi penentuan posisi start).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
