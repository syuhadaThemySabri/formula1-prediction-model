# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Checkpoint / Target:** `CP-S1_sprint_pole` (CP-S1: Sprint Pole Position)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `78.4%`

## Ringkasan Analisis

Pada 2026 Round 2 (Chinese Grand Prix, checkpoint CP-S1 untuk target Sprint Pole Position), model Causal-Ensemble menempatkan RUS (Mercedes) di posisi pertama dengan probabilitas 51.8% (implied fair odds 1.93x). Dua penantang terdekat adalah ANT (Mercedes) di 18.3% dan NOR (McLaren) di 8.3%, dengan total pangsa peluang Top-3 sebesar 78.4%. Selisih 33.6 poin persentase terhadap pesaing terdekat menunjukkan posisi RUS jauh lebih dominan pada snapshot CP-S1.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada RUS (Mercedes), dengan rentang estimasi 33.0% hingga 48.7% (selisih 15.7 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada NOR (McLaren) dengan rentang 7.3% hingga 11.9%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | RUS | Mercedes | - | 51.8% | 1.93x | 48.7% | 33.0% | 44.8% | 35.1% |
| 2 | ANT | Mercedes | - | 18.3% | 5.48x | 24.8% | 11.4% | 15.2% | 12.6% |
| 3 | NOR | McLaren | - | 8.3% | 12.07x | 7.3% | 11.5% | 10.0% | 11.9% |
| 4 | VER | Red Bull Racing | - | 7.2% | 13.96x | 5.0% | 20.2% | 5.9% | 7.5% |
| 5 | LEC | Ferrari | - | 6.5% | 15.30x | 5.6% | 9.8% | 9.0% | 10.8% |
| 6 | PIA | McLaren | - | 5.2% | 19.38x | 4.9% | 7.5% | 6.8% | 11.3% |
| 7 | HAM | Ferrari | - | 1.3% | 75.88x | 1.7% | 2.3% | 1.8% | 3.5% |
| 8 | HAD | Red Bull Racing | - | 0.5% | 203.14x | 0.8% | 1.0% | 0.7% | 1.2% |
| 9 | LAW | Racing Bulls | - | 0.2% | 509.14x | 0.3% | 0.7% | 0.4% | 1.1% |
| 10 | BEA | Haas F1 Team | - | 0.2% | 522.30x | 0.3% | 0.5% | 0.4% | 0.7% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan RUS terutama ditopang oleh Combined Quali Rating (Z-Score) (+0.67) dan Race Pace Rating vs Leader (+0.48). Di sisi lain, ANT menjaga daya saingnya melalui Combined Quali Rating (Z-Score) (+0.60) dan Race Pace Rating vs Leader (+0.42). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. RUS (Mercedes, 51.8%). Pendorong: Combined Quali Rating (Z-Score) (+0.67), Race Pace Rating vs Leader (+0.48), FP Quali-Sim Pace (Z-Score) (+0.47). Penahan: Driver Race Skill vs Leader (-0.03), FP Long-Run Pace (Z-Score) (-0.02).
2. ANT (Mercedes, 18.3%). Pendorong: Combined Quali Rating (Z-Score) (+0.60), Race Pace Rating vs Leader (+0.42), FP Quali-Sim Pace (Z-Score) (+0.37). Penahan: Straight-to-Corner Balance (Z-Score) (-0.16), Driver Quali Skill Rating (-0.13).
3. NOR (McLaren, 8.3%). Pendorong: Race Pace Rating vs Leader (+0.53), FP Quali-Sim Pace (Z-Score) (+0.48), Constructor Race Rating (Z-Score) (+0.38). Penahan: Quali Pace Rating vs Leader (-0.12), Combined Quali Rating (Z-Score) (-0.10).

*Keterangan singkatan: Quali: Qualifying (sesi kualifikasi penentuan posisi start); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
