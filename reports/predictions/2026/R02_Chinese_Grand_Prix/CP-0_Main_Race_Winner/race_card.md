# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Checkpoint / Target:** `CP-0_main_win` (CP-0: Main Race Winner)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `65.9%`

## Ringkasan Analisis

Pada 2026 Round 2 (Chinese Grand Prix, checkpoint CP-0 untuk target Main Race Winner), model Causal-Ensemble menempatkan VER (Red Bull Racing) di posisi pertama dengan probabilitas 24.2% (implied fair odds 4.14x). Dua penantang terdekat adalah RUS (Mercedes) di 21.7% dan LEC (Ferrari) di 20.0%, dengan total pangsa peluang Top-3 sebesar 65.9%. Jarak antara VER dan RUS hanya 2.5 poin persentase, menandakan persaingan sangat ketat dan sensitif terhadap strategi pit atau Safety Car.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada VER (Red Bull Racing), dengan rentang estimasi 17.0% hingga 49.2% (selisih 32.2 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada NOR (McLaren) dengan rentang 10.3% hingga 15.4%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | VER | Red Bull Racing | - | 24.2% | 4.14x | 17.5% | 49.2% | 17.0% | 22.3% |
| 2 | RUS | Mercedes | - | 21.7% | 4.61x | 18.3% | 19.1% | 19.0% | 26.4% |
| 3 | LEC | Ferrari | - | 20.0% | 5.01x | 30.6% | 8.8% | 17.3% | 15.4% |
| 4 | NOR | McLaren | - | 14.8% | 6.77x | 14.5% | 10.3% | 15.4% | 13.6% |
| 5 | ANT | Mercedes | - | 10.3% | 9.68x | 6.5% | 4.9% | 18.0% | 18.2% |
| 6 | PIA | McLaren | - | 5.5% | 18.11x | 7.5% | 3.9% | 5.2% | 2.4% |
| 7 | HAM | Ferrari | - | 2.3% | 43.66x | 4.8% | 1.9% | 1.3% | 0.5% |
| 8 | HAD | Red Bull Racing | - | 0.4% | 263.39x | 0.1% | 0.5% | 0.8% | 0.3% |
| 9 | BOR | Audi | - | 0.2% | 552.38x | 0.1% | 0.2% | 0.4% | 0.1% |
| 10 | LIN | Racing Bulls | - | 0.2% | 644.44x | 0.0% | 0.4% | 0.4% | 0.2% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan VER terutama ditopang oleh Race Pace Rating vs Leader (+0.87) dan Combined Quali Rating (Z-Score) (+0.52). Di sisi lain, RUS menjaga daya saingnya melalui Race Pace Rating vs Leader (+0.88) dan Recent Quali Form (5-Race EWMA) (+0.52). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. VER (Red Bull Racing, 24.2%). Pendorong: Race Pace Rating vs Leader (+0.87), Combined Quali Rating (Z-Score) (+0.52), Recent Quali Form (5-Race EWMA) (+0.49). Penahan: Driver Experience (Career Starts) (-0.11), Combined Quali Uncertainty (sigma) (-0.05).
2. RUS (Mercedes, 21.7%). Pendorong: Race Pace Rating vs Leader (+0.88), Recent Quali Form (5-Race EWMA) (+0.52), Combined Quali Rating (Z-Score) (+0.48). Penahan: Driver Experience (Career Starts) (-0.10), Driver Quali Skill vs Leader (-0.04).
3. LEC (Ferrari, 20.0%). Pendorong: Race Pace Rating vs Leader (+1.18), Recent Quali Form (5-Race EWMA) (+0.51), Combined Quali Rating (Z-Score) (+0.50). Penahan: Driver Experience (Career Starts) (-0.11), Driver Quali Skill vs Leader (-0.09).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; EWMA: Exponentially Weighted Moving Average (rata-rata bergerak berbobot yang lebih menekankan seri terbaru); sigma: Ketidakpastian epistemik prior (semakin besar nilainya, semakin besar ruang pembaruan dari data sesi baru).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
