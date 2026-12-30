# Laporan Prediksi F1: 2027 Round 1 (Australian Grand Prix)

- **Checkpoint / Target:** `CP-0_main_pole` (CP-0: Main Pole Position)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `conventional` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `57.9%`

## Ringkasan Analisis

Pada 2027 Round 1 (Australian Grand Prix, checkpoint CP-0 untuk target Main Pole Position), model Causal-Ensemble menempatkan VER (Red Bull Racing) di posisi pertama dengan probabilitas 22.6% (implied fair odds 4.42x). Dua penantang terdekat adalah RUS (Mercedes) di 18.0% dan ANT (Mercedes) di 17.2%, dengan total pangsa peluang Top-3 sebesar 57.9%. Jarak antara VER dan RUS hanya 4.6 poin persentase, menandakan persaingan sangat ketat dan sensitif terhadap strategi pit atau Safety Car.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada RUS (Mercedes), dengan rentang estimasi 10.5% hingga 22.3% (selisih 11.8 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada LEC (Ferrari) dengan rentang 4.4% hingga 6.5%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | VER | Red Bull Racing | - | 22.6% | 4.42x | 22.9% | 26.9% | 18.6% | 18.7% |
| 2 | RUS | Mercedes | - | 18.0% | 5.54x | 17.9% | 10.5% | 19.0% | 22.3% |
| 3 | ANT | Mercedes | - | 17.2% | 5.80x | 17.2% | 15.7% | 20.4% | 12.4% |
| 4 | NOR | McLaren | - | 11.5% | 8.72x | 12.4% | 12.9% | 10.7% | 8.6% |
| 5 | HAD | Red Bull Racing | - | 9.2% | 10.92x | 10.8% | 6.3% | 7.9% | 11.1% |
| 6 | LEC | Ferrari | - | 5.7% | 17.63x | 4.4% | 6.3% | 5.0% | 6.5% |
| 7 | PIA | McLaren | - | 5.4% | 18.40x | 6.5% | 7.1% | 3.1% | 6.2% |
| 8 | HAM | Ferrari | - | 3.4% | 29.12x | 3.7% | 4.9% | 2.5% | 3.1% |
| 9 | GAS | Alpine | - | 1.6% | 63.72x | 0.9% | 1.5% | 1.2% | 3.4% |
| 10 | LAW | Racing Bulls | - | 1.0% | 103.13x | 1.1% | 1.7% | 0.7% | 0.8% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan VER terutama ditopang oleh Quali Pace Rating vs Leader (+0.58) dan Recent Quali Form (5-Race EWMA) (+0.56). Di sisi lain, RUS menjaga daya saingnya melalui Recent Quali Form (5-Race EWMA) (+0.62) dan Quali Pace Rating vs Leader (+0.48). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. VER (Red Bull Racing, 22.6%). Pendorong: Quali Pace Rating vs Leader (+0.58), Recent Quali Form (5-Race EWMA) (+0.56), Race Pace Rating vs Leader (+0.41). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.10).
2. RUS (Mercedes, 18.0%). Pendorong: Recent Quali Form (5-Race EWMA) (+0.62), Quali Pace Rating vs Leader (+0.48), Recent Quali Form (3-Race EWMA) (+0.30). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.09).
3. ANT (Mercedes, 17.2%). Pendorong: Recent Quali Form (5-Race EWMA) (+0.61), Quali Pace Rating vs Leader (+0.46), Race Pace Rating vs Leader (+0.35). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.11).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama.*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
