# Laporan Prediksi F1: 2027 Round 1 (Australian Grand Prix)

- **Checkpoint / Target:** `CP-0_main_win` (CP-0: Main Race Winner)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `conventional` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `65.4%`

## Ringkasan Analisis

Pada 2027 Round 1 (Australian Grand Prix, checkpoint CP-0 untuk target Main Race Winner), model Causal-Ensemble menempatkan VER (Red Bull Racing) di posisi pertama dengan probabilitas 36.6% (implied fair odds 2.73x). Dua penantang terdekat adalah ANT (Mercedes) di 19.6% dan RUS (Mercedes) di 9.1%, dengan total pangsa peluang Top-3 sebesar 65.4%. Selisih 17.0 poin persentase terhadap pesaing terdekat menunjukkan posisi VER jauh lebih dominan pada snapshot CP-0.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada VER (Red Bull Racing), dengan rentang estimasi 22.1% hingga 53.4% (selisih 31.4 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada LEC (Ferrari) dengan rentang 4.7% hingga 8.6%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | VER | Red Bull Racing | - | 36.6% | 2.73x | 53.4% | 34.4% | 25.4% | 22.1% |
| 2 | ANT | Mercedes | - | 19.6% | 5.09x | 16.2% | 15.8% | 26.4% | 19.5% |
| 3 | RUS | Mercedes | - | 9.1% | 10.99x | 5.1% | 8.0% | 10.9% | 15.0% |
| 4 | NOR | McLaren | - | 8.9% | 11.23x | 5.2% | 13.3% | 8.3% | 10.4% |
| 5 | LEC | Ferrari | - | 7.0% | 14.27x | 8.6% | 5.3% | 4.8% | 4.7% |
| 6 | HAD | Red Bull Racing | - | 5.9% | 16.83x | 3.5% | 5.5% | 5.8% | 8.9% |
| 7 | PIA | McLaren | - | 5.3% | 18.93x | 3.0% | 6.8% | 3.5% | 8.0% |
| 8 | HAM | Ferrari | - | 4.2% | 23.99x | 4.4% | 4.7% | 2.4% | 2.6% |
| 9 | GAS | Alpine | - | 0.7% | 143.95x | 0.2% | 1.0% | 0.9% | 2.0% |
| 10 | LAW | Racing Bulls | - | 0.5% | 197.31x | 0.1% | 1.2% | 0.9% | 1.5% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan VER terutama ditopang oleh Race Pace Rating vs Leader (+1.42) dan Recent Quali Form (5-Race EWMA) (+0.48). Di sisi lain, ANT menjaga daya saingnya melalui Race Pace Rating vs Leader (+1.07) dan Recent Quali Form (5-Race EWMA) (+0.56). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. VER (Red Bull Racing, 36.6%). Pendorong: Race Pace Rating vs Leader (+1.42), Recent Quali Form (5-Race EWMA) (+0.48), Quali Pace Rating vs Leader (+0.27). Penahan: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.11).
2. ANT (Mercedes, 19.6%). Pendorong: Race Pace Rating vs Leader (+1.07), Recent Quali Form (5-Race EWMA) (+0.56), Quali Pace Rating vs Leader (+0.19). Penahan: Combined Quali Rating (Z-Score) (-0.13), Combined Race Rating (Z-Score) (-0.09).
3. RUS (Mercedes, 9.1%). Pendorong: Recent Quali Form (5-Race EWMA) (+0.64), Quali Pace Rating vs Leader (+0.22), Race Pace Rating vs Leader (+0.18). Penahan: Combined Quali Rating (Z-Score) (-0.18), Combined Race Rating (Z-Score) (-0.07).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama.*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
