# F1 Prediction Briefing: 2026 Round 2 (Chinese Grand Prix)

- **Session / Target:** `CP-Q_main_pole` (CP-Q: Main Pole Position)
- **Active Model:** `Causal-Ensemble` (22 cars on grid)
- **Weekend Format:** `sprint_qualifying` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Share:** `83.4%`

## Session Analysis

Russell (Mercedes) holds a commanding single-lap advantage at Shanghai with a 59.6% pole probability, clear of Antonelli (Mercedes, 18.2%) by 41.4 percentage points. Benchmark pole pace projects around 1:31.275, with the Q3 cut-off near 1:32.922.

Together, the top three represent 83.4% of the field probability across 22 cars. Historical track evolution from the latest practice session averages -0.54%, rewarding teams that peak on their final Q3 run. Tyre preparation on the out-lap and clean track position in the final shootout sector will decide whether Mercedes converts practice speed into P1.

Model families align closely across the leading pack, with the widest band on Russell (Mercedes) between 43.5% and 65.8%. Tightest consensus sits on Piastri (McLaren) within 2.6% to 5.8%.

## Top 10 Contenders

| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | - | 59.6% | 1.68x | 65.8% | 43.5% | 60.0% | 50.7% |
| 2 | Antonelli (ANT) | Mercedes | - | 18.2% | 5.50x | 18.9% | 10.7% | 22.2% | 16.1% |
| 3 | Verstappen (VER) | Red Bull Racing | - | 5.7% | 17.70x | 3.1% | 12.2% | 4.6% | 6.2% |
| 4 | Norris (NOR) | McLaren | - | 5.3% | 18.82x | 4.1% | 12.3% | 2.5% | 8.8% |
| 5 | Leclerc (LEC) | Ferrari | - | 4.4% | 22.78x | 2.4% | 10.9% | 2.6% | 7.5% |
| 6 | Piastri (PIA) | McLaren | - | 3.8% | 26.42x | 2.8% | 5.6% | 2.6% | 5.8% |
| 7 | Hamilton (HAM) | Ferrari | - | 1.7% | 58.21x | 2.4% | 3.6% | 0.6% | 2.0% |
| 8 | Hadjar (HAD) | Red Bull Racing | - | 0.5% | 196.28x | 0.2% | 0.3% | 1.3% | 0.6% |
| 9 | Bearman (BEA) | Haas F1 Team | - | 0.1% | 811.68x | 0.0% | 0.1% | 0.2% | 0.3% |
| 10 | Lawson (LAW) | Racing Bulls | - | 0.1% | 819.18x | 0.0% | 0.1% | 0.2% | 0.3% |

## Projected Qualifying Lap Times (Top 10 / Q3 Cut-Off)

| Pos | Driver | Constructor | Projected Lap | P10-P90 Window | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | 1:31.275 | 1:30.259 - 1:32.290 | +0.000s |
| 2 | Antonelli (ANT) | Mercedes | 1:31.536 | 1:30.521 - 1:32.551 | +0.262s |
| 3 | Norris (NOR) | McLaren | 1:31.847 | 1:30.841 - 1:32.854 | +0.573s |
| 4 | Hamilton (HAM) | Ferrari | 1:31.918 | 1:30.911 - 1:32.925 | +0.643s |
| 5 | Piastri (PIA) | McLaren | 1:31.925 | 1:30.918 - 1:32.931 | +0.650s |
| 6 | Leclerc (LEC) | Ferrari | 1:32.066 | 1:31.060 - 1:33.073 | +0.792s |
| 7 | Verstappen (VER) | Red Bull Racing | 1:32.335 | 1:31.317 - 1:33.353 | +1.061s |
| 8 | Gasly (GAS) | Alpine | 1:32.710 | 1:31.704 - 1:33.717 | +1.436s |
| 9 | Hadjar (HAD) | Red Bull Racing | 1:32.796 | 1:31.782 - 1:33.811 | +1.522s |
| 10 | Bearman (BEA) | Haas F1 Team | 1:32.922 | 1:31.916 - 1:33.929 | +1.648s |

## Key Performance Drivers (Top 3 Contenders)

Russell's margin is anchored primarily by Combined Quali Rating (Z-Score) (+0.60) and Recent Quali Form (5-Race EWMA) (+0.56). The main drag on Russell's edge is Combined Race Rating (Z-Score) (-0.07). In response, Antonelli stays competitive through Combined Quali Rating (Z-Score) (+0.54) and FP Quali-Sim Pace (Z-Score) (+0.43), meaning any shift in opening-lap position or early tyre drop-off can rapidly compress the gap between the top two.

1. Russell (RUS, Mercedes, 59.6%). Positive drivers: Combined Quali Rating (Z-Score) (+0.60), Recent Quali Form (5-Race EWMA) (+0.56), FP Quali-Sim Pace (Z-Score) (+0.42). Negative drags: Combined Race Rating (Z-Score) (-0.07), Straight-to-Corner Balance (Z-Score) (-0.06).
2. Antonelli (ANT, Mercedes, 18.2%). Positive drivers: Combined Quali Rating (Z-Score) (+0.54), FP Quali-Sim Pace (Z-Score) (+0.43), Combined Race Pace Rating (+0.42). Negative drags: Recent Quali Form (5-Race EWMA) (-0.16), Driver Race Skill Rating (-0.08).
3. Verstappen (VER, Red Bull Racing, 5.7%). Positive drivers: Combined Quali Rating (Z-Score) (+0.53), Recent Quali Form (5-Race EWMA) (+0.44), Combined Race Pace Rating (+0.33). Negative drags: FP Quali-Sim Pace Gap (%) (-0.21), FP Quali-Sim Pace (Z-Score) (-0.19).

*Abbreviations: Quali: Qualifying (one-lap shootout setting the starting grid); Z-Score: Standardized score relative to the grid mean and standard deviation within the same session; EWMA: Exponentially Weighted Moving Average (recency-weighted rolling form across recent rounds); FP: Free Practice (FP1, FP2, or FP3 track sessions); Quali-Sim: Qualifying Simulation (fastest low-fuel single lap during Free Practice).*

Full editorial dossier available in [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
