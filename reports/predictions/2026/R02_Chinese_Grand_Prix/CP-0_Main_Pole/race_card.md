# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Checkpoint / Target:** `CP-0_main_pole` (CP-0: Main Pole Position)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `71.9%`

## Ringkasan Analisis

Pada 2026 Round 2 (Chinese Grand Prix, checkpoint CP-0 untuk target Main Pole Position), model Causal-Ensemble menempatkan RUS (Mercedes) di posisi pertama dengan probabilitas 31.8% (implied fair odds 3.14x). Dua penantang terdekat adalah VER (Red Bull Racing) di 28.1% dan ANT (Mercedes) di 11.9%, dengan total pangsa peluang Top-3 sebesar 71.9%. Jarak antara RUS dan VER hanya 3.7 poin persentase, menandakan persaingan sangat ketat dan sensitif terhadap strategi pit atau Safety Car.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada VER (Red Bull Racing), dengan rentang estimasi 15.6% hingga 40.5% (selisih 25.0 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada PIA (McLaren) dengan rentang 2.1% hingga 8.9%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | RUS | Mercedes | - | 31.8% | 3.14x | 34.8% | 23.0% | 33.6% | 25.1% |
| 2 | VER | Red Bull Racing | - | 28.1% | 3.56x | 40.5% | 38.2% | 15.6% | 20.6% |
| 3 | ANT | Mercedes | - | 11.9% | 8.37x | 11.8% | 6.9% | 19.2% | 8.6% |
| 4 | LEC | Ferrari | - | 9.6% | 10.37x | 3.8% | 10.3% | 9.1% | 16.4% |
| 5 | NOR | McLaren | - | 8.1% | 12.31x | 3.0% | 10.9% | 6.9% | 14.0% |
| 6 | PIA | McLaren | - | 4.8% | 20.65x | 2.1% | 4.8% | 4.5% | 8.9% |
| 7 | HAD | Red Bull Racing | - | 1.8% | 56.51x | 1.9% | 0.9% | 2.2% | 2.0% |
| 8 | HAM | Ferrari | - | 1.6% | 62.65x | 1.4% | 2.4% | 1.1% | 1.8% |
| 9 | LIN | Racing Bulls | - | 0.4% | 239.09x | 0.3% | 0.6% | 0.5% | 0.4% |
| 10 | HUL | Audi | - | 0.3% | 372.96x | 0.1% | 0.2% | 0.4% | 0.6% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan RUS terutama ditopang oleh Combined Quali Rating (Z-Score) (+0.65) dan Recent Quali Form (5-Race EWMA) (+0.61). Di sisi lain, VER menjaga daya saingnya melalui Combined Quali Rating (Z-Score) (+0.59) dan Recent Quali Form (5-Race EWMA) (+0.58). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. RUS (Mercedes, 31.8%). Pendorong: Combined Quali Rating (Z-Score) (+0.65), Recent Quali Form (5-Race EWMA) (+0.61), Quali Pace Rating vs Leader (+0.42). Penahan: Combined Race Rating (Z-Score) (-0.14), Driver Race Skill vs Leader (-0.04).
2. VER (Red Bull Racing, 28.1%). Pendorong: Combined Quali Rating (Z-Score) (+0.59), Recent Quali Form (5-Race EWMA) (+0.58), Quali Pace Rating vs Leader (+0.51). Penahan: Driver Circuit Affinity (EB) (-0.20), Combined Race Rating (Z-Score) (-0.15).
3. ANT (Mercedes, 11.9%). Pendorong: Combined Quali Rating (Z-Score) (+0.66), Race Pace Rating vs Leader (+0.40), Quali Pace Rating vs Leader (+0.38). Penahan: Combined Race Rating (Z-Score) (-0.09), Recent Quali Form (5-Race EWMA) (-0.07).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); EB: Empirical Bayes (estimasi probabilitas yang distabilkan terhadap prior historis).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
