# F1 Prediction Briefing: 2026 Round 2 (Chinese Grand Prix)

- **Session / Target:** `CP-0_main_win` (CP-0: Main Race Winner)
- **Active Model:** `Causal-Ensemble` (22 cars on grid)
- **Weekend Format:** `sprint_qualifying` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Share:** `65.9%`

## Session Analysis

Ahead of the 2026 Chinese Grand Prix in Shanghai, Verstappen (Red Bull Racing) leads the pre-weekend win projection at 24.2%, followed by Russell of Mercedes (21.7%) and Leclerc (Ferrari, 20.0%). Under the 2027 energy-split reset, pre-practice priors retain wide error bars until long-run telemetry is observed.

From the pit wall (56 laps, 24.5s green pit loss, 50% historical SC/VSC rate), the baseline reference is 2-Stop: M -> H -> H targeting Lap 11-15 & 32-36. Heavy degradation favors a 2-stop by 2.0s over stretching a 1-stop.

Model disagreement peaks on Verstappen (Red Bull Racing), spanning 17.0% to 49.2% (32.2 pp spread). This reflects tension between weekend track position / practice pace and longer-horizon historical race ratings. Tightest consensus sits on Norris (McLaren) within 10.3% to 15.4%.

## Top 10 Contenders

| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Verstappen (VER) | Red Bull Racing | - | 24.2% | 4.14x | 17.5% | 49.2% | 17.0% | 22.3% |
| 2 | Russell (RUS) | Mercedes | - | 21.7% | 4.61x | 18.3% | 19.1% | 19.0% | 26.4% |
| 3 | Leclerc (LEC) | Ferrari | - | 20.0% | 5.01x | 30.6% | 8.8% | 17.3% | 15.4% |
| 4 | Norris (NOR) | McLaren | - | 14.8% | 6.77x | 14.5% | 10.3% | 15.4% | 13.6% |
| 5 | Antonelli (ANT) | Mercedes | - | 10.3% | 9.68x | 6.5% | 4.9% | 18.0% | 18.2% |
| 6 | Piastri (PIA) | McLaren | - | 5.5% | 18.11x | 7.5% | 3.9% | 5.2% | 2.4% |
| 7 | Hamilton (HAM) | Ferrari | - | 2.3% | 43.66x | 4.8% | 1.9% | 1.3% | 0.5% |
| 8 | Hadjar (HAD) | Red Bull Racing | - | 0.4% | 263.39x | 0.1% | 0.5% | 0.8% | 0.3% |
| 9 | Bortoleto (BOR) | Audi | - | 0.2% | 552.38x | 0.1% | 0.2% | 0.4% | 0.1% |
| 10 | Lindblad (LIN) | Racing Bulls | - | 0.2% | 644.44x | 0.0% | 0.4% | 0.4% | 0.2% |

## Pit Stop Strategy & Race Pace

At 33.0 C track temperature, baseline degradation runs 0.115 s/lap on Medium and 0.057 s/lap on Hard. 2-Stop: M -> H -> H (Lap 11-15 & 32-36) sets the time benchmark, while Leclerc carries the strongest tyre-preservation index among front-runners. Pit-crew telemetry gives Mercedes a -0.11s execution edge over the grid median, widening their undercut margin.

- **Race Distance:** 56 laps (5.451 km) | **Pit Loss:** 24.5s (SC: 14.2s) | **SC/VSC Rate:** 50%

| Rank | Strategy | Pit Window | Time Delta | SC Saving |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 2-Stop: M -> H -> H | Lap 11-15 & 32-36 | Baseline | -8.2s |
| 2 | 1-Stop: H -> M | Lap 34-37 | +2.0s | -5.7s |
| 3 | 1-Stop: M -> H | Lap 19-22 | +2.3s | -5.7s |
| 4 | 1-Stop: S -> H | Lap 17-21 | +2.5s | -5.7s |

## Key Performance Drivers (Top 3 Contenders)

Verstappen's margin is anchored primarily by Race Pace Rating vs Leader (+0.87) and Combined Quali Rating (Z-Score) (+0.52). The main drag on Verstappen's edge is Driver Experience (Career Starts) (-0.11). In response, Russell stays competitive through Race Pace Rating vs Leader (+0.88) and Recent Quali Form (5-Race EWMA) (+0.52), meaning any shift in opening-lap position or early tyre drop-off can rapidly compress the gap between the top two.

1. Verstappen (VER, Red Bull Racing, 24.2%). Positive drivers: Race Pace Rating vs Leader (+0.87), Combined Quali Rating (Z-Score) (+0.52), Recent Quali Form (5-Race EWMA) (+0.49). Negative drags: Driver Experience (Career Starts) (-0.11), Combined Quali Uncertainty (sigma) (-0.05).
2. Russell (RUS, Mercedes, 21.7%). Positive drivers: Race Pace Rating vs Leader (+0.88), Recent Quali Form (5-Race EWMA) (+0.52), Combined Quali Rating (Z-Score) (+0.48). Negative drags: Driver Experience (Career Starts) (-0.10), Driver Quali Skill vs Leader (-0.04).
3. Leclerc (LEC, Ferrari, 20.0%). Positive drivers: Race Pace Rating vs Leader (+1.18), Recent Quali Form (5-Race EWMA) (+0.51), Combined Quali Rating (Z-Score) (+0.50). Negative drags: Driver Experience (Career Starts) (-0.11), Driver Quali Skill vs Leader (-0.09).

*Abbreviations: Quali: Qualifying (one-lap shootout setting the starting grid); Z-Score: Standardized score relative to the grid mean and standard deviation within the same session; EWMA: Exponentially Weighted Moving Average (recency-weighted rolling form across recent rounds); sigma: Bayesian prior epistemic uncertainty (higher values allow faster updating from new telemetry).*

Full editorial dossier available in [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
