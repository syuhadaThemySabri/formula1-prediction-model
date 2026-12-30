# F1 Prediction Briefing — 2027 Round 1: Australian Grand Prix

- **Checkpoint / Task:** `CP-0_main_pole` (`CP-0` → `Main Pole Position`)
- **Promoted Model:** `Causal-Ensemble` (`22` cars on grid)
- **Weekend Format:** `conventional` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Combined Share:** `57.9%`

## Top-10 Predicted Contenders

| Rank | Driver | Team | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | **VER** | Red Bull Racing | - | **22.6%** | 4.42x | 22.9% | 26.9% | 18.6% | 18.7% |
| 2 | **RUS** | Mercedes | - | **18.0%** | 5.54x | 17.9% | 10.5% | 19.0% | 22.3% |
| 3 | **ANT** | Mercedes | - | **17.2%** | 5.80x | 17.2% | 15.7% | 20.4% | 12.4% |
| 4 | **NOR** | McLaren | - | **11.5%** | 8.72x | 12.4% | 12.9% | 10.7% | 8.6% |
| 5 | **HAD** | Red Bull Racing | - | **9.2%** | 10.92x | 10.8% | 6.3% | 7.9% | 11.1% |
| 6 | **LEC** | Ferrari | - | **5.7%** | 17.63x | 4.4% | 6.3% | 5.0% | 6.5% |
| 7 | **PIA** | McLaren | - | **5.4%** | 18.40x | 6.5% | 7.1% | 3.1% | 6.2% |
| 8 | **HAM** | Ferrari | - | **3.4%** | 29.12x | 3.7% | 4.9% | 2.5% | 3.1% |
| 9 | **GAS** | Alpine | - | **1.6%** | 63.72x | 0.9% | 1.5% | 1.2% | 3.4% |
| 10 | **LAW** | Racing Bulls | - | **1.0%** | 103.13x | 1.1% | 1.7% | 0.7% | 0.8% |

## Key Exact TreeSHAP Drivers (Top-3 Contenders)

1. **VER (Red Bull Racing — 22.6%)**: Boosters: `total_quali_mu__rel_to_best` (`+0.58`), `driver_ewma_quali_5` (`+0.56`), `total_race_mu__rel_to_best` (`+0.41`) | Drags: `total_quali_mu_zscore` (`-0.17`), `total_race_mu_zscore` (`-0.10`)
2. **RUS (Mercedes — 18.0%)**: Boosters: `driver_ewma_quali_5` (`+0.62`), `total_quali_mu__rel_to_best` (`+0.48`), `driver_ewma_quali_3` (`+0.30`) | Drags: `total_quali_mu_zscore` (`-0.17`), `total_race_mu_zscore` (`-0.09`)
3. **ANT (Mercedes — 17.2%)**: Boosters: `driver_ewma_quali_5` (`+0.61`), `total_quali_mu__rel_to_best` (`+0.46`), `total_race_mu__rel_to_best` (`+0.35`) | Drags: `total_quali_mu_zscore` (`-0.17`), `total_race_mu_zscore` (`-0.11`)

![Prediction Card](prediction_card.png)
