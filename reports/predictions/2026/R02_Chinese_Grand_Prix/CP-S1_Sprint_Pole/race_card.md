# F1 Prediction Briefing: 2026 Round 2 (Chinese Grand Prix)

- **Session / Target:** `CP-S1_sprint_pole` (CP-S1: Sprint Pole Position)
- **Active Model:** `Causal-Ensemble` (22 cars on grid)
- **Weekend Format:** `sprint_qualifying` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Share:** `78.4%`

## Session Analysis

Russell (Mercedes) holds a commanding single-lap advantage at Shanghai with a 51.8% pole probability, clear of Antonelli (Mercedes, 18.3%) by 33.6 percentage points. Benchmark pole pace projects around 1:30.903, with the Q3 cut-off near 1:32.396.

Together, the top three represent 78.4% of the field probability across 22 cars. Historical track evolution from the latest practice session averages -2.56%, rewarding teams that peak on their final Q3 run. Tyre preparation on the out-lap and clean track position in the final shootout sector will decide whether Mercedes converts practice speed into P1.

Model families align closely across the leading pack, with the widest band on Russell (Mercedes) between 33.0% and 48.7%. Tightest consensus sits on Norris (McLaren) within 7.3% to 11.9%.

## Top 10 Contenders

| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | - | 51.8% | 1.93x | 48.7% | 33.0% | 44.8% | 35.1% |
| 2 | Antonelli (ANT) | Mercedes | - | 18.3% | 5.48x | 24.8% | 11.4% | 15.2% | 12.6% |
| 3 | Norris (NOR) | McLaren | - | 8.3% | 12.07x | 7.3% | 11.5% | 10.0% | 11.9% |
| 4 | Verstappen (VER) | Red Bull Racing | - | 7.2% | 13.96x | 5.0% | 20.2% | 5.9% | 7.5% |
| 5 | Leclerc (LEC) | Ferrari | - | 6.5% | 15.30x | 5.6% | 9.8% | 9.0% | 10.8% |
| 6 | Piastri (PIA) | McLaren | - | 5.2% | 19.38x | 4.9% | 7.5% | 6.8% | 11.3% |
| 7 | Hamilton (HAM) | Ferrari | - | 1.3% | 75.88x | 1.7% | 2.3% | 1.8% | 3.5% |
| 8 | Hadjar (HAD) | Red Bull Racing | - | 0.5% | 203.14x | 0.8% | 1.0% | 0.7% | 1.2% |
| 9 | Lawson (LAW) | Racing Bulls | - | 0.2% | 509.14x | 0.3% | 0.7% | 0.4% | 1.1% |
| 10 | Bearman (BEA) | Haas F1 Team | - | 0.2% | 522.30x | 0.3% | 0.5% | 0.4% | 0.7% |

## Projected Qualifying Lap Times (Top 10 / Q3 Cut-Off)

| Pos | Driver | Constructor | Projected Lap | P10-P90 Window | Gap |
| :---: | :--- | :--- | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | 1:30.903 | 1:29.546 - 1:32.260 | +0.000s |
| 2 | Antonelli (ANT) | Mercedes | 1:31.076 | 1:29.719 - 1:32.433 | +0.173s |
| 3 | Norris (NOR) | McLaren | 1:31.420 | 1:30.069 - 1:32.771 | +0.517s |
| 4 | Leclerc (LEC) | Ferrari | 1:31.525 | 1:30.173 - 1:32.876 | +0.621s |
| 5 | Piastri (PIA) | McLaren | 1:31.535 | 1:30.184 - 1:32.886 | +0.632s |
| 6 | Verstappen (VER) | Red Bull Racing | 1:31.680 | 1:30.321 - 1:33.040 | +0.777s |
| 7 | Hamilton (HAM) | Ferrari | 1:31.871 | 1:30.520 - 1:33.222 | +0.968s |
| 8 | Hadjar (HAD) | Red Bull Racing | 1:32.158 | 1:30.801 - 1:33.515 | +1.255s |
| 9 | Bearman (BEA) | Haas F1 Team | 1:32.338 | 1:30.987 - 1:33.689 | +1.435s |
| 10 | Lawson (LAW) | Racing Bulls | 1:32.396 | 1:31.043 - 1:33.748 | +1.492s |

## Key Performance Drivers (Top 3 Contenders)

Russell's margin is anchored primarily by Combined Quali Rating (Z-Score) (+0.67) and Race Pace Rating vs Leader (+0.48). The main drag on Russell's edge is Driver Race Skill vs Leader (-0.03). In response, Antonelli stays competitive through Combined Quali Rating (Z-Score) (+0.60) and Race Pace Rating vs Leader (+0.42), meaning any shift in opening-lap position or early tyre drop-off can rapidly compress the gap between the top two.

1. Russell (RUS, Mercedes, 51.8%). Positive drivers: Combined Quali Rating (Z-Score) (+0.67), Race Pace Rating vs Leader (+0.48), FP Quali-Sim Pace (Z-Score) (+0.47). Negative drags: Driver Race Skill vs Leader (-0.03), FP Long-Run Pace (Z-Score) (-0.02).
2. Antonelli (ANT, Mercedes, 18.3%). Positive drivers: Combined Quali Rating (Z-Score) (+0.60), Race Pace Rating vs Leader (+0.42), FP Quali-Sim Pace (Z-Score) (+0.37). Negative drags: Straight-to-Corner Balance (Z-Score) (-0.16), Driver Quali Skill Rating (-0.13).
3. Norris (NOR, McLaren, 8.3%). Positive drivers: Race Pace Rating vs Leader (+0.53), FP Quali-Sim Pace (Z-Score) (+0.48), Constructor Race Rating (Z-Score) (+0.38). Negative drags: Quali Pace Rating vs Leader (-0.12), Combined Quali Rating (Z-Score) (-0.10).

*Abbreviations: Quali: Qualifying (one-lap shootout setting the starting grid); Z-Score: Standardized score relative to the grid mean and standard deviation within the same session; FP: Free Practice (FP1, FP2, or FP3 track sessions); Quali-Sim: Qualifying Simulation (fastest low-fuel single lap during Free Practice).*

Full editorial dossier available in [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
