# F1 Prediction Briefing: 2027 Round 1 (Australian Grand Prix)

- **Session / Target:** `CP-0_main_win` (CP-0: Main Race Winner)
- **Active Model:** `Causal-Ensemble` (22 cars on grid)
- **Weekend Format:** `conventional` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Share:** `65.4%`

## Session Analysis

Ahead of the 2027 Australian Grand Prix in Melbourne, Verstappen (Red Bull Racing) leads the pre-weekend win projection at 36.6%, followed by Antonelli of Mercedes (19.6%) and Russell (Mercedes, 9.1%). Under the 2027 energy-split reset, pre-practice priors retain wide error bars until long-run telemetry is observed.

From the pit wall (58 laps, 21.4s green pit loss, 80% historical SC/VSC rate), the baseline reference is 1-Stop: H -> M targeting Lap 33-37. A 1-stop saves 4.6s over the quickest 2-stop in green-flag running.

Model disagreement peaks on Verstappen (Red Bull Racing), spanning 22.1% to 53.4% (31.4 pp spread). This reflects tension between weekend track position / practice pace and longer-horizon historical race ratings. Tightest consensus sits on Leclerc (Ferrari) within 4.7% to 8.6%.

## Top 10 Contenders

| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | - | 36.6% | 2.73x | 53.4% | 34.4% | 25.4% | 22.1% |
| 2 | Antonelli (ANT) | Mercedes | - | 19.6% | 5.09x | 16.2% | 15.8% | 26.4% | 19.5% |
| 3 | Russell (RUS) | Mercedes | - | 9.1% | 10.99x | 5.1% | 8.0% | 10.9% | 15.0% |
| 4 | Norris (NOR) | McLaren | - | 8.9% | 11.23x | 5.2% | 13.3% | 8.3% | 10.4% |
| 5 | Leclerc (LEC) | Ferrari | - | 7.0% | 14.27x | 8.6% | 5.3% | 4.8% | 4.7% |
| 6 | Hadjar (HAD) | Red Bull Racing | - | 5.9% | 16.83x | 3.5% | 5.5% | 5.8% | 8.9% |
| 7 | Piastri (PIA) | McLaren | - | 5.3% | 18.93x | 3.0% | 6.8% | 3.5% | 8.0% |
| 8 | Hamilton (HAM) | Ferrari | - | 4.2% | 23.99x | 4.4% | 4.7% | 2.4% | 2.6% |
| 9 | Gasly (GAS) | Alpine | - | 0.7% | 143.95x | 0.2% | 1.0% | 0.9% | 2.0% |
| 10 | Lawson (LAW) | Racing Bulls | - | 0.5% | 197.31x | 0.1% | 1.2% | 0.9% | 1.5% |

## Pit Stop Strategy & Race Pace

At 33.0 C track temperature, baseline degradation runs 0.062 s/lap on Medium and 0.031 s/lap on Hard. 1-Stop: H -> M (Lap 33-37) sets the time benchmark, while Verstappen carries the strongest tyre-preservation index among front-runners. Front-running pit crews sit within 0.1s of each other, making clean-air track position the decisive undercut lever.

- **Race Distance:** 58 laps (5.278 km) | **Pit Loss:** 21.4s (SC: 12.4s) | **SC/VSC Rate:** 80%

| Rank | Strategy | Pit Window | Time Delta | SC Saving |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 1-Stop: H -> M | Lap 33-37 | Baseline | -4.9s |
| 2 | 1-Stop: M -> H | Lap 21-25 | +0.3s | -4.9s |
| 3 | 2-Stop: M -> H -> H | Lap 13-17 & 34-39 | +4.6s | -7.2s |
| 4 | 2-Stop: M -> H -> M | Lap 15-19 & 40-44 | +5.3s | -7.2s |

## Key Performance Drivers (Top 3 Contenders)

Verstappen's margin is anchored primarily by Race Pace Rating vs Leader (+1.42) and Recent Quali Form (5-Race EWMA) (+0.48). The main drag on Verstappen's edge is Combined Quali Rating (Z-Score) (-0.17). In response, Antonelli stays competitive through Race Pace Rating vs Leader (+1.07) and Recent Quali Form (5-Race EWMA) (+0.56), meaning any shift in opening-lap position or early tyre drop-off can rapidly compress the gap between the top two.

1. Verstappen (VER, Red Bull Racing, 36.6%). Positive drivers: Race Pace Rating vs Leader (+1.42), Recent Quali Form (5-Race EWMA) (+0.48), Quali Pace Rating vs Leader (+0.27). Negative drags: Combined Quali Rating (Z-Score) (-0.17), Combined Race Rating (Z-Score) (-0.11).
2. Antonelli (ANT, Mercedes, 19.6%). Positive drivers: Race Pace Rating vs Leader (+1.07), Recent Quali Form (5-Race EWMA) (+0.56), Quali Pace Rating vs Leader (+0.19). Negative drags: Combined Quali Rating (Z-Score) (-0.13), Combined Race Rating (Z-Score) (-0.09).
3. Russell (RUS, Mercedes, 9.1%). Positive drivers: Recent Quali Form (5-Race EWMA) (+0.64), Quali Pace Rating vs Leader (+0.22), Race Pace Rating vs Leader (+0.18). Negative drags: Combined Quali Rating (Z-Score) (-0.18), Combined Race Rating (Z-Score) (-0.07).

*Abbreviations: Quali: Qualifying (one-lap shootout setting the starting grid); EWMA: Exponentially Weighted Moving Average (recency-weighted rolling form across recent rounds); Z-Score: Standardized score relative to the grid mean and standard deviation within the same session.*

Full editorial dossier available in [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
