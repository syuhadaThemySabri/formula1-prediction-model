# F1 Prediction Briefing — 2026 Round 2: Chinese Grand Prix

- **Checkpoint / Task:** `CP-R_main_win` (`CP-R` → `Main Race Winner`)
- **Promoted Model:** `Causal-Ensemble` (`22` cars on grid)
- **Weekend Format:** `sprint_qualifying` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Combined Share:** `86.0%`

## Top-10 Predicted Contenders

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **ANT** | Mercedes | P1 | **52.2%** | 1.91x | 42.0% | 14.9% | 78.3% | 29.7% |
| 2 | **RUS** | Mercedes | P2 | **21.7%** | 4.61x | 28.0% | 37.6% | 6.8% | 22.2% |
| 3 | **LEC** | Ferrari | P4 | **12.0%** | 8.32x | 9.5% | 12.3% | 8.0% | 19.8% |
| 4 | **HAM** | Ferrari | P3 | **4.6%** | 21.87x | 12.3% | 3.6% | 2.8% | 5.9% |
| 5 | **VER** | Red Bull Racing | P8 | **3.7%** | 26.86x | 0.8% | 15.6% | 1.6% | 3.4% |
| 6 | **NOR** | McLaren | P6 | **3.2%** | 31.54x | 2.6% | 10.4% | 1.0% | 10.3% |
| 7 | **PIA** | McLaren | P5 | **2.2%** | 45.32x | 4.1% | 5.2% | 0.7% | 7.6% |
| 8 | **HAD** | Red Bull Racing | P9 | **0.1%** | 834.04x | 0.2% | 0.1% | 0.1% | 0.2% |
| 9 | **GAS** | Alpine | P7 | **0.1%** | 1802.42x | 0.3% | 0.0% | 0.1% | 0.1% |
| 10 | **BEA** | Haas F1 Team | P10 | **0.1%** | 1967.44x | 0.1% | 0.1% | 0.1% | 0.1% |

## Key Exact TreeSHAP Drivers (Top-3 Contenders)

1. **ANT (Mercedes — 52.2%)**: Boosters: `best_quali_sim_gap_pct` (`+0.91`), `grid_x_overtaking_diff` (`+0.65`), `best_quali_sim_zscore` (`+0.65`) | Drags: `driver_quali_mu__rel_to_best` (`-0.05`), `total_race_mu_zscore` (`-0.04`)
2. **RUS (Mercedes — 21.7%)**: Boosters: `grid_x_overtaking_diff` (`+0.41`), `grid_position` (`+0.40`), `grid_position__rel_to_best` (`+0.37`) | Drags: `best_quali_sim_teammate_delta_pct` (`-0.26`), `driver_quali_mu__rel_to_best` (`-0.09`)
3. **LEC (Ferrari — 12.0%)**: Boosters: `total_race_mu__rel_to_best` (`+0.52`), `driver_ewma_quali_5` (`+0.38`), `best_quali_sim_zscore` (`+0.31`) | Drags: `long_run_pace_gap_pct` (`-0.10`), `speed_st_zscore` (`-0.08`)

![Prediction Card](prediction_card.png)
