# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Checkpoint / Target:** `CP-Q_main_pole` (CP-Q: Main Pole Position)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `83.4%`

## Ringkasan Analisis

Pada 2026 Round 2 (Chinese Grand Prix, checkpoint CP-Q untuk target Main Pole Position), model Causal-Ensemble menempatkan RUS (Mercedes) di posisi pertama dengan probabilitas 59.6% (implied fair odds 1.68x). Dua penantang terdekat adalah ANT (Mercedes) di 18.2% dan VER (Red Bull Racing) di 5.7%, dengan total pangsa peluang Top-3 sebesar 83.4%. Selisih 41.4 poin persentase terhadap pesaing terdekat menunjukkan posisi RUS jauh lebih dominan pada snapshot CP-Q.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada RUS (Mercedes), dengan rentang estimasi 43.5% hingga 65.8% (selisih 22.3 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada PIA (McLaren) dengan rentang 2.6% hingga 5.8%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | RUS | Mercedes | - | 59.6% | 1.68x | 65.8% | 43.5% | 60.0% | 50.7% |
| 2 | ANT | Mercedes | - | 18.2% | 5.50x | 18.9% | 10.7% | 22.2% | 16.1% |
| 3 | VER | Red Bull Racing | - | 5.7% | 17.70x | 3.1% | 12.2% | 4.6% | 6.2% |
| 4 | NOR | McLaren | - | 5.3% | 18.82x | 4.1% | 12.3% | 2.5% | 8.8% |
| 5 | LEC | Ferrari | - | 4.4% | 22.78x | 2.4% | 10.9% | 2.6% | 7.5% |
| 6 | PIA | McLaren | - | 3.8% | 26.42x | 2.8% | 5.6% | 2.6% | 5.8% |
| 7 | HAM | Ferrari | - | 1.7% | 58.21x | 2.4% | 3.6% | 0.6% | 2.0% |
| 8 | HAD | Red Bull Racing | - | 0.5% | 196.28x | 0.2% | 0.3% | 1.3% | 0.6% |
| 9 | BEA | Haas F1 Team | - | 0.1% | 811.68x | 0.0% | 0.1% | 0.2% | 0.3% |
| 10 | LAW | Racing Bulls | - | 0.1% | 819.18x | 0.0% | 0.1% | 0.2% | 0.3% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan RUS terutama ditopang oleh Combined Quali Rating (Z-Score) (+0.60) dan Recent Quali Form (5-Race EWMA) (+0.56). Di sisi lain, ANT menjaga daya saingnya melalui Combined Quali Rating (Z-Score) (+0.54) dan FP Quali-Sim Pace (Z-Score) (+0.43). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. RUS (Mercedes, 59.6%). Pendorong: Combined Quali Rating (Z-Score) (+0.60), Recent Quali Form (5-Race EWMA) (+0.56), FP Quali-Sim Pace (Z-Score) (+0.42). Penahan: Combined Race Rating (Z-Score) (-0.07), Straight-to-Corner Balance (Z-Score) (-0.06).
2. ANT (Mercedes, 18.2%). Pendorong: Combined Quali Rating (Z-Score) (+0.54), FP Quali-Sim Pace (Z-Score) (+0.43), Combined Race Pace Rating (+0.42). Penahan: Recent Quali Form (5-Race EWMA) (-0.16), Driver Race Skill Rating (-0.08).
3. VER (Red Bull Racing, 5.7%). Pendorong: Combined Quali Rating (Z-Score) (+0.53), Recent Quali Form (5-Race EWMA) (+0.44), Combined Race Pace Rating (+0.33). Penahan: FP Quali-Sim Pace Gap (%) (-0.21), FP Quali-Sim Pace (Z-Score) (-0.19).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
