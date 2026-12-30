# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Checkpoint / Target:** `CP-R_main_win` (CP-R: Main Race Winner)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `86.0%`

## Ringkasan Analisis

Pada 2026 Round 2 (Chinese Grand Prix, checkpoint CP-R untuk target Main Race Winner), model Causal-Ensemble menempatkan ANT (Mercedes dari start P1) di posisi pertama dengan probabilitas 52.2% (implied fair odds 1.91x). Dua penantang terdekat adalah RUS (Mercedes dari start P2) di 21.7% dan LEC (Ferrari) di 12.0%, dengan total pangsa peluang Top-3 sebesar 86.0%. Selisih 30.5 poin persentase terhadap pesaing terdekat menunjukkan posisi ANT jauh lebih dominan pada snapshot CP-R.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada ANT (Mercedes), dengan rentang estimasi 14.9% hingga 78.3% (selisih 63.4 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada NOR (McLaren) dengan rentang 1.0% hingga 10.4%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | ANT | Mercedes | P1 | 52.2% | 1.91x | 42.0% | 14.9% | 78.3% | 29.7% |
| 2 | RUS | Mercedes | P2 | 21.7% | 4.61x | 28.0% | 37.6% | 6.8% | 22.2% |
| 3 | LEC | Ferrari | P4 | 12.0% | 8.32x | 9.5% | 12.3% | 8.0% | 19.8% |
| 4 | HAM | Ferrari | P3 | 4.6% | 21.87x | 12.3% | 3.6% | 2.8% | 5.9% |
| 5 | VER | Red Bull Racing | P8 | 3.7% | 26.86x | 0.8% | 15.6% | 1.6% | 3.4% |
| 6 | NOR | McLaren | P6 | 3.2% | 31.54x | 2.6% | 10.4% | 1.0% | 10.3% |
| 7 | PIA | McLaren | P5 | 2.2% | 45.32x | 4.1% | 5.2% | 0.7% | 7.6% |
| 8 | HAD | Red Bull Racing | P9 | 0.1% | 834.04x | 0.2% | 0.1% | 0.1% | 0.2% |
| 9 | GAS | Alpine | P7 | 0.1% | 1802.42x | 0.3% | 0.0% | 0.1% | 0.1% |
| 10 | BEA | Haas F1 Team | P10 | 0.1% | 1967.44x | 0.1% | 0.1% | 0.1% | 0.1% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan ANT terutama ditopang oleh FP Quali-Sim Pace Gap (%) (+0.91) dan Grid x Circuit Overtaking Difficulty (+0.65). Di sisi lain, RUS menjaga daya saingnya melalui Grid x Circuit Overtaking Difficulty (+0.41) dan Starting Grid Position (+0.40). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. ANT (Mercedes, 52.2%). Pendorong: FP Quali-Sim Pace Gap (%) (+0.91), Grid x Circuit Overtaking Difficulty (+0.65), FP Quali-Sim Pace (Z-Score) (+0.65). Penahan: Driver Quali Skill vs Leader (-0.05), Combined Race Rating (Z-Score) (-0.04).
2. RUS (Mercedes, 21.7%). Pendorong: Grid x Circuit Overtaking Difficulty (+0.41), Starting Grid Position (+0.40), Starting Grid Offset from Pole (+0.37). Penahan: FP Quali-Sim Delta vs Teammate (%) (-0.26), Driver Quali Skill vs Leader (-0.09).
3. LEC (Ferrari, 12.0%). Pendorong: Race Pace Rating vs Leader (+0.52), Recent Quali Form (5-Race EWMA) (+0.38), FP Quali-Sim Pace (Z-Score) (+0.31). Penahan: FP Long-Run Race Pace Gap (%) (-0.10), Straight-Line Speed Trap (Z-Score) (-0.08).

*Keterangan singkatan: FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; Quali: Qualifying (sesi kualifikasi penentuan posisi start); EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
