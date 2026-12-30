# F1 Prediction Briefing — 2027 Round 1: Australian Grand Prix

- **Checkpoint / Task:** `CP-0_main_win` (`CP-0` → `Main Race Winner`)
- **Promoted Model:** `Causal-Ensemble` (`22` cars on grid)
- **Weekend Format:** `conventional` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Combined Share:** `65.4%`

## Top-10 Predicted Contenders

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **VER** | Red Bull Racing | - | **36.6%** | 2.73x | 53.4% | 34.4% | 25.4% | 22.1% |
| 2 | **ANT** | Mercedes | - | **19.6%** | 5.09x | 16.2% | 15.8% | 26.4% | 19.5% |
| 3 | **RUS** | Mercedes | - | **9.1%** | 10.99x | 5.1% | 8.0% | 10.9% | 15.0% |
| 4 | **NOR** | McLaren | - | **8.9%** | 11.23x | 5.2% | 13.3% | 8.3% | 10.4% |
| 5 | **LEC** | Ferrari | - | **7.0%** | 14.27x | 8.6% | 5.3% | 4.8% | 4.7% |
| 6 | **HAD** | Red Bull Racing | - | **5.9%** | 16.83x | 3.5% | 5.5% | 5.8% | 8.9% |
| 7 | **PIA** | McLaren | - | **5.3%** | 18.93x | 3.0% | 6.8% | 3.5% | 8.0% |
| 8 | **HAM** | Ferrari | - | **4.2%** | 23.99x | 4.4% | 4.7% | 2.4% | 2.6% |
| 9 | **GAS** | Alpine | - | **0.7%** | 143.95x | 0.2% | 1.0% | 0.9% | 2.0% |
| 10 | **LAW** | Racing Bulls | - | **0.5%** | 197.31x | 0.1% | 1.2% | 0.9% | 1.5% |

## Key Exact TreeSHAP Drivers (Top-3 Contenders)

1. **VER (Red Bull Racing — 36.6%)**: Boosters: `total_race_mu__rel_to_best` (`+1.42`), `driver_ewma_quali_5` (`+0.48`), `total_quali_mu__rel_to_best` (`+0.27`) | Drags: `total_quali_mu_zscore` (`-0.17`), `total_race_mu_zscore` (`-0.11`)
2. **ANT (Mercedes — 19.6%)**: Boosters: `total_race_mu__rel_to_best` (`+1.07`), `driver_ewma_quali_5` (`+0.56`), `total_quali_mu__rel_to_best` (`+0.19`) | Drags: `total_quali_mu_zscore` (`-0.13`), `total_race_mu_zscore` (`-0.09`)
3. **RUS (Mercedes — 9.1%)**: Boosters: `driver_ewma_quali_5` (`+0.64`), `total_quali_mu__rel_to_best` (`+0.22`), `total_race_mu__rel_to_best` (`+0.18`) | Drags: `total_quali_mu_zscore` (`-0.18`), `total_race_mu_zscore` (`-0.07`)

![Prediction Card](prediction_card.png)
