# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Sesi / Target:** `CP-S1_sprint_pole` (CP-S1: Sprint Pole Position)
- **Model Aktif:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `78.4%`

## Ringkasan Analisis

Russell (Mercedes) memegang kendali dalam perburuan sprint pole position di Shanghai dengan peluang 51.8%, unggul 33.6 poin dari Antonelli (Mercedes, 18.3%). Catatan waktu pole diproyeksikan berada di kisaran 1:30.903. Kecepatan satu lap pada sesi latihan membuat Mercedes berada di posisi paling siap menuju babak penentuan grid.

Dari sisi taktik pit wall (56 lap, pit loss sekitar 24.5 detik), acuan tercepat adalah 1-Stop: S -> H dengan jendela pit Lap 18-21. Opsi 1-stop lebih hemat 4.2 detik dibanding 2-stop tercepat pada kondisi kering normal. Dengan peluang Safety Car atau VSC historis 50%, waktu masuk pit akan sangat sensitif terhadap potensi undercut.

Pandangan empat famili model relatif selaras. Variasi terbesar ada pada Russell (Mercedes) di kisaran 33.0% hingga 48.7%. Kesepakatan paling rapat tercatat pada Norris (McLaren) dengan sebaran hanya 7.3% sampai 11.9%.

## 10 Kandidat Teratas

| Rank | Pembalap | Konstruktor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | - | 51.8% | 1.93x | 48.7% | 33.0% | 44.8% | 35.1% |
| 2 | Antonelli (ANT) | Mercedes | - | 18.3% | 5.48x | 24.8% | 11.4% | 15.2% | 12.6% |
| 3 | Norris (NOR) | McLaren | - | 8.3% | 12.07x | 7.3% | 11.5% | 10.0% | 11.9% |
| 4 | Verstappen (VER) | Red Bull Racing | - | 7.2% | 13.96x | 5.0% | 20.2% | 5.9% | 7.5% |
| 5 | Leclerc (LEC) | Ferrari | - | 6.5% | 15.30x | 5.6% | 9.8% | 9.0% | 10.8% |
| 6 | Piastri (PIA) | McLaren | - | 5.2% | 19.38x | 4.9% | 7.5% | 6.8% | 11.3% |
| 7 | Hamilton (HAM) | Ferrari | - | 1.3% | 75.88x | 1.7% | 2.3% | 1.8% | 3.5% |
| 8 | Hadjar (HAD) | Red Bull Racing | - | 0.5% | 203.14x | 0.8% | 1.0% | 0.7% | 1.2% |
| 9 | Lawson (LAW) | Racing Bulls | - | 0.2% | 509.14x | 0.3% | 0.7% | 0.4% | 1.1% |
| 10 | Bearman (BEA) | Haas F1 Team | - | 0.2% | 522.30x | 0.3% | 0.5% | 0.4% | 0.7% |

## Strategi Pit Stop & Proyeksi Race Pace

Pada suhu aspal 21.9 C, ban Medium terdegradasi sekitar 0.107 detik/lap dan Hard sekitar 0.052 detik/lap. Pola 1-Stop: S -> H (Lap 18-21) menjadi acuan tercepat, dengan Antonelli memiliki profil keawetan ban paling kuat di kelompok depan. Dari data pit stop historis, kru Mercedes mencatat eksekusi paling efisien (-0.11 detik vs median grid), memberi margin penting bila terjadi adu undercut.

- **Jarak Lomba:** 56 lap (5.451 km) | **Pit Loss:** 24.5 dtk (SC: 14.2 dtk) | **Potensi SC/VSC:** 50%

| Peringkat | Strategi | Pit Window | Selisih Waktu | Penghematan SC |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 1-Stop: S -> H | Lap 18-21 | Acuan | 5.7 dtk |
| 2 | 2-Stop: S -> M -> H | Lap 14-17 & 28-32 | +4.2 dtk | 8.2 dtk |
| 3 | 1-Stop: H -> M | Lap 33-37 | +4.8 dtk | 5.7 dtk |
| 4 | 1-Stop: M -> H | Lap 19-23 | +5.1 dtk | 5.7 dtk |

## Proyeksi Waktu Lap Kualifikasi (Top-5)

| Pos | Pembalap | Konstruktor | Estimasi Lap | Rentang P10-P90 | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | 1:30.903 | 1:29.546 - 1:32.260 | +0.000s |
| 2 | Antonelli (ANT) | Mercedes | 1:31.076 | 1:29.719 - 1:32.433 | +0.173s |
| 3 | Norris (NOR) | McLaren | 1:31.420 | 1:30.069 - 1:32.771 | +0.517s |
| 4 | Leclerc (LEC) | Ferrari | 1:31.525 | 1:30.173 - 1:32.876 | +0.621s |
| 5 | Piastri (PIA) | McLaren | 1:31.535 | 1:30.184 - 1:32.886 | +0.632s |

## Faktor Penentu Kinerja (Top-3 Kandidat)

Keunggulan Russell paling banyak dibangun oleh Combined Quali Rating (Z-Score) (+0.67) dan Race Pace Rating vs Leader (+0.48). Titik rentan utama Russell ada pada Driver Race Skill vs Leader (-0.03). Di sisi lawan, Antonelli tetap menekan lewat Combined Quali Rating (Z-Score) (+0.60) serta Race Pace Rating vs Leader (+0.42), sehingga perubahan kecil pada start atau degradasi stint awal dapat segera memangkas jarak peluang keduanya.

1. Russell (RUS, Mercedes, 51.8%). Pendorong: Combined Quali Rating (Z-Score) (+0.67), Race Pace Rating vs Leader (+0.48), FP Quali-Sim Pace (Z-Score) (+0.47). Penahan: Driver Race Skill vs Leader (-0.03), FP Long-Run Pace (Z-Score) (-0.02).
2. Antonelli (ANT, Mercedes, 18.3%). Pendorong: Combined Quali Rating (Z-Score) (+0.60), Race Pace Rating vs Leader (+0.42), FP Quali-Sim Pace (Z-Score) (+0.37). Penahan: Straight-to-Corner Balance (Z-Score) (-0.16), Driver Quali Skill Rating (-0.13).
3. Norris (NOR, McLaren, 8.3%). Pendorong: Race Pace Rating vs Leader (+0.53), FP Quali-Sim Pace (Z-Score) (+0.48), Constructor Race Rating (Z-Score) (+0.38). Penahan: Quali Pace Rating vs Leader (-0.12), Combined Quali Rating (Z-Score) (-0.10).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
