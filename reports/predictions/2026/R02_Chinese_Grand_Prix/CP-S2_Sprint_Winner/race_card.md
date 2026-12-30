# Laporan Prediksi F1: 2026 Round 2 (Chinese Grand Prix)

- **Checkpoint / Target:** `CP-S2_sprint_win` (CP-S2: Sprint Race Winner)
- **Model Promosi:** `Causal-Ensemble` (22 mobil pada grid)
- **Format Akhir Pekan:** `sprint_qualifying` | **Skenario:** `Baseline (Actual/Forecast)`
- **Verifikasi Jumlah Probabilitas:** `100.00%` | **Total Peluang Top-3:** `98.4%`

## Ringkasan Analisis

Pada 2026 Round 2 (Chinese Grand Prix, checkpoint CP-S2 untuk target Sprint Race Winner), model Causal-Ensemble menempatkan RUS (Mercedes dari start SP1) di posisi pertama dengan probabilitas 82.9% (implied fair odds 1.21x). Dua penantang terdekat adalah ANT (Mercedes dari start SP2) di 9.3% dan NOR (McLaren) di 6.2%, dengan total pangsa peluang Top-3 sebesar 98.4%. Selisih 73.6 poin persentase terhadap pesaing terdekat menunjukkan posisi RUS jauh lebih dominan pada snapshot CP-S2.

Di antara enam kandidat teratas, perbedaan pandangan terbesar antar 4 famili model terjadi pada RUS (Mercedes), dengan rentang estimasi 46.2% hingga 87.4% (selisih 41.2 poin persentase). Sebaliknya, kesepakatan paling rapat tercatat pada HAM (Ferrari) dengan rentang 0.8% hingga 3.4%. Penggabungan Log-Opinion Pool meredam bias masing-masing model dan menjaga jumlah probabilitas grid tepat 100.00%.

## 10 Kandidat Teratas

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | RUS | Mercedes | SP1 | 82.9% | 1.21x | 71.8% | 55.6% | 87.4% | 46.2% |
| 2 | ANT | Mercedes | SP2 | 9.3% | 10.77x | 18.3% | 8.6% | 4.9% | 12.5% |
| 3 | NOR | McLaren | SP3 | 6.2% | 16.01x | 7.2% | 10.1% | 4.5% | 19.3% |
| 4 | HAM | Ferrari | SP4 | 0.7% | 135.51x | 1.8% | 1.3% | 0.8% | 3.4% |
| 5 | PIA | McLaren | SP5 | 0.4% | 236.47x | 0.6% | 3.0% | 0.2% | 4.9% |
| 6 | LEC | Ferrari | SP6 | 0.3% | 333.19x | 0.3% | 3.4% | 0.6% | 3.8% |
| 7 | VER | Red Bull Racing | SP8 | 0.1% | 703.00x | 0.0% | 17.8% | 0.9% | 8.1% |
| 8 | GAS | Alpine | SP7 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.0% | 0.2% |
| 9 | BEA | Haas F1 Team | SP9 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.0% | 0.2% |
| 10 | HAD | Red Bull Racing | SP10 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.1% | 0.4% |

## Faktor Penentu Exact TreeSHAP (Top-3 Kandidat)

Berdasarkan dekomposisi exact TreeSHAP, keunggulan RUS terutama ditopang oleh Starting Grid Position (+1.11) dan FP Quali-Sim Pace (Z-Score) (+0.86). Di sisi lain, ANT menjaga daya saingnya melalui Starting Grid Position (+0.85) dan FP Quali-Sim Pace (Z-Score) (+0.75). Seluruh nilai SHAP bersifat aditif dalam skala log-odds sebelum dikonversi melalui softmax listwise dan kalibrasi.

1. RUS (Mercedes, 82.9%). Pendorong: Starting Grid Position (+1.11), FP Quali-Sim Pace (Z-Score) (+0.86), FP Quali-Sim Gap vs Leader (%) (+0.61). Penahan: FP Long-Run Pace (Z-Score) (-0.10), Tyre Degradation Slope (s/lap) (-0.07).
2. ANT (Mercedes, 9.3%). Pendorong: Starting Grid Position (+0.85), FP Quali-Sim Pace (Z-Score) (+0.75), Grid x Circuit Overtaking Difficulty (+0.46). Penahan: FP Quali-Sim Delta vs Teammate (%) (-0.29), FP Long-Run Pace (Z-Score) (-0.11).
3. NOR (McLaren, 6.2%). Pendorong: Starting Grid Position (+0.70), Grid x Circuit Overtaking Difficulty (+0.52), FP Quali-Sim Pace (Z-Score) (+0.47). Penahan: FP Quali-Sim Pace Gap (%) (-0.09), Driver Quali Skill vs Leader (-0.06).

*Keterangan singkatan: FP: Free Practice (sesi latihan bebas FP1, FP2, atau FP3); Quali-Sim: Qualifying Simulation (lap tunggal tercepat saat Free Practice dengan bahan bakar rendah); Z-Score: Skor terstandarisasi relatif terhadap rata-rata dan simpangan baku grid pada sesi yang sama; Quali: Qualifying (sesi kualifikasi penentuan posisi start).*

Laporan lengkap tersedia pada [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
