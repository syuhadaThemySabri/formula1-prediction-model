# F1 Prediction Briefing: 2026 Round 2 (Chinese Grand Prix)

- **Session / Target:** `CP-0_main_pole` (CP-0: Main Pole Position)
- **Active Model:** `Causal-Ensemble` (22 cars on grid)
- **Weekend Format:** `sprint_qualifying` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Share:** `71.9%`

## Session Analysis

Heading into Shanghai (2026), Russell (Mercedes) opens as the pre-weekend pole benchmark at 31.8%, ahead of Verstappen (Red Bull Racing, 28.1%) and Antonelli (Mercedes, 11.9%). Benchmark pole pace projects around 1:31.671, with the Q3 cut-off near 1:32.795.

With no on-track practice data logged yet, the front-row picture carries wide prior uncertainty (especially under the 2027 powertrain adjustments). The top three contenders account for 71.9% of total pole probability before FP1 telemetry reshapes the single-lap hierarchy.

Model disagreement peaks on Verstappen (Red Bull Racing), spanning 15.6% to 40.5% (25.0 pp spread). This reflects tension between weekend track position / practice pace and longer-horizon historical race ratings. Tightest consensus sits on Piastri (McLaren) within 2.1% to 8.9%.

## Top 10 Contenders

| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | - | 31.8% | 3.14x | 34.8% | 23.0% | 33.6% | 25.1% |
| 2 | Verstappen (VER) | Red Bull Racing | - | 28.1% | 3.56x | 40.5% | 38.2% | 15.6% | 20.6% |
| 3 | Antonelli (ANT) | Mercedes | - | 11.9% | 8.37x | 11.8% | 6.9% | 19.2% | 8.6% |
| 4 | Leclerc (LEC) | Ferrari | - | 9.6% | 10.37x | 3.8% | 10.3% | 9.1% | 16.4% |
| 5 | Norris (NOR) | McLaren | - | 8.1% | 12.31x | 3.0% | 10.9% | 6.9% | 14.0% |
| 6 | Piastri (PIA) | McLaren | - | 4.8% | 20.65x | 2.1% | 4.8% | 4.5% | 8.9% |
| 7 | Hadjar (HAD) | Red Bull Racing | - | 1.8% | 56.51x | 1.9% | 0.9% | 2.2% | 2.0% |
| 8 | Hamilton (HAM) | Ferrari | - | 1.6% | 62.65x | 1.4% | 2.4% | 1.1% | 1.8% |
| 9 | Lindblad (LIN) | Racing Bulls | - | 0.4% | 239.09x | 0.3% | 0.6% | 0.5% | 0.4% |
| 10 | Hulkenberg (HUL) | Audi | - | 0.3% | 372.96x | 0.1% | 0.2% | 0.4% | 0.6% |

## Projected Qualifying Lap Times (Top 10 / Q3 Cut-Off)

| Pos | Driver | Constructor | Projected Lap | P10-P90 Window | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | 1:31.671 | 1:29.930 - 1:33.412 | +0.000s |
| 2 | Russell (RUS) | Mercedes | 1:31.702 | 1:29.962 - 1:33.441 | +0.031s |
| 3 | Antonelli (ANT) | Mercedes | 1:31.921 | 1:30.182 - 1:33.660 | +0.250s |
| 4 | Leclerc (LEC) | Ferrari | 1:32.147 | 1:30.413 - 1:33.881 | +0.476s |
| 5 | Norris (NOR) | McLaren | 1:32.201 | 1:30.466 - 1:33.935 | +0.530s |
| 6 | Piastri (PIA) | McLaren | 1:32.269 | 1:30.535 - 1:34.003 | +0.598s |
| 7 | Hadjar (HAD) | Red Bull Racing | 1:32.292 | 1:30.553 - 1:34.031 | +0.621s |
| 8 | Hamilton (HAM) | Ferrari | 1:32.354 | 1:30.619 - 1:34.088 | +0.683s |
| 9 | Lindblad (LIN) | Racing Bulls | 1:32.681 | 1:30.945 - 1:34.417 | +1.010s |
| 10 | Lawson (LAW) | Racing Bulls | 1:32.795 | 1:31.060 - 1:34.530 | +1.124s |

## Key Performance Drivers (Top 3 Contenders)

Russell's margin is anchored primarily by Combined Quali Rating (Z-Score) (+0.65) and Recent Quali Form (5-Race EWMA) (+0.61). The main drag on Russell's edge is Combined Race Rating (Z-Score) (-0.14). In response, Verstappen stays competitive through Combined Quali Rating (Z-Score) (+0.59) and Recent Quali Form (5-Race EWMA) (+0.58), meaning any shift in opening-lap position or early tyre drop-off can rapidly compress the gap between the top two.

1. Russell (RUS, Mercedes, 31.8%). Positive drivers: Combined Quali Rating (Z-Score) (+0.65), Recent Quali Form (5-Race EWMA) (+0.61), Quali Pace Rating vs Leader (+0.42). Negative drags: Combined Race Rating (Z-Score) (-0.14), Driver Race Skill vs Leader (-0.04).
2. Verstappen (VER, Red Bull Racing, 28.1%). Positive drivers: Combined Quali Rating (Z-Score) (+0.59), Recent Quali Form (5-Race EWMA) (+0.58), Quali Pace Rating vs Leader (+0.51). Negative drags: Driver Circuit Affinity (EB) (-0.20), Combined Race Rating (Z-Score) (-0.15).
3. Antonelli (ANT, Mercedes, 11.9%). Positive drivers: Combined Quali Rating (Z-Score) (+0.66), Race Pace Rating vs Leader (+0.40), Quali Pace Rating vs Leader (+0.38). Negative drags: Combined Race Rating (Z-Score) (-0.09), Recent Quali Form (5-Race EWMA) (-0.07).

*Abbreviations: Quali: Qualifying (one-lap shootout setting the starting grid); Z-Score: Standardized score relative to the grid mean and standard deviation within the same session; EWMA: Exponentially Weighted Moving Average (recency-weighted rolling form across recent rounds); EB: Empirical Bayes (rate stabilized with hierarchical historical shrinkage).*

Full editorial dossier available in [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
