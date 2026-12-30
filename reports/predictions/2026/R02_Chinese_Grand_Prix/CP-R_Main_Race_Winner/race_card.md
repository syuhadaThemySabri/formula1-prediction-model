# F1 Prediction Briefing: 2026 Round 2 (Chinese Grand Prix)

- **Session / Target:** `CP-R_main_win` (CP-R: Main Race Winner)
- **Active Model:** `Causal-Ensemble (5-Model + Strategy)` (22 cars on grid)
- **Weekend Format:** `sprint_qualifying` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Share:** `90.9%`

## Session Analysis

Antonelli (Mercedes) lines up from P1 in Shanghai as the decisive race favorite at 55.4%. The closest challenge comes from teammate Russell (25.6%) starting P2, while Leclerc (Ferrari, 9.9%) anchors the next tier if tyre wear or a mid-race Safety Car opens an alternative strategic lane.

From the pit wall (56 laps, 24.5s green pit loss, 50% historical SC/VSC rate), the baseline reference is 1-Stop: S -> H targeting Lap 19-23. A 1-stop saves 4.2s over the quickest 2-stop in green-flag running.

Model disagreement peaks on Antonelli (Mercedes), spanning 14.9% to 78.3% (63.4 pp spread). This reflects tension between weekend track position / practice pace and longer-horizon historical race ratings. Tightest consensus sits on Piastri (McLaren) within 0.7% to 7.6%.

## Top 10 Contenders

| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Antonelli (ANT) | Mercedes | P1 | 55.4% | 1.81x | 42.0% | 14.9% | 78.3% | 29.7% |
| 2 | Russell (RUS) | Mercedes | P2 | 25.6% | 3.91x | 28.0% | 37.6% | 6.8% | 22.2% |
| 3 | Leclerc (LEC) | Ferrari | P4 | 9.9% | 10.08x | 9.5% | 12.3% | 8.0% | 19.8% |
| 4 | Hamilton (HAM) | Ferrari | P3 | 2.9% | 34.04x | 12.3% | 3.6% | 2.8% | 5.9% |
| 5 | Norris (NOR) | McLaren | P6 | 2.7% | 36.49x | 2.6% | 10.4% | 1.0% | 10.3% |
| 6 | Piastri (PIA) | McLaren | P5 | 1.6% | 61.79x | 4.1% | 5.2% | 0.7% | 7.6% |
| 7 | Verstappen (VER) | Red Bull Racing | P8 | 1.6% | 62.66x | 0.8% | 15.6% | 1.6% | 3.4% |
| 8 | Hadjar (HAD) | Red Bull Racing | P9 | 0.0% | 2101.02x | 0.2% | 0.1% | 0.1% | 0.2% |
| 9 | Gasly (GAS) | Alpine | P7 | 0.0% | 2550.73x | 0.3% | 0.0% | 0.1% | 0.1% |
| 10 | Bearman (BEA) | Haas F1 Team | P10 | 0.0% | 4517.19x | 0.1% | 0.1% | 0.1% | 0.1% |

## Pit Stop Strategy & Race Pace

At 31.2 C track temperature, baseline degradation runs 0.108 s/lap on Medium and 0.056 s/lap on Hard. 1-Stop: S -> H (Lap 19-23) sets the time benchmark, while Russell carries the strongest tyre-preservation index among front-runners. Pit-crew telemetry gives Mercedes a -0.11s execution edge over the grid median, widening their undercut margin.

- **Race Distance:** 56 laps (5.451 km) | **Pit Loss:** 24.5s (SC: 14.2s) | **SC/VSC Rate:** 50%

| Rank | Strategy | Pit Window | Time Delta | SC Saving |
| :---: | :--- | :--- | :---: | :---: |
| 1 | 1-Stop: S -> H | Lap 19-23 | Baseline | -5.7s |
| 2 | 2-Stop: S -> M -> H | Lap 15-19 & 30-34 | +4.2s | -8.2s |
| 3 | 2-Stop: S -> M -> M | Lap 18-21 & 36-40 | +12.0s | -8.2s |
| 4 | 2-Stop: M -> H -> H | Lap 11-15 & 32-38 | +12.2s | -8.2s |

## Key Performance Drivers (Top 3 Contenders)

Antonelli's margin is anchored primarily by FP Quali-Sim Pace Gap (%) (+0.91) and Grid x Circuit Overtaking Difficulty (+0.65). The main drag on Antonelli's edge is Driver Quali Skill vs Leader (-0.05). In response, Russell stays competitive through Grid x Circuit Overtaking Difficulty (+0.41) and Starting Grid Position (+0.40), meaning any shift in opening-lap position or early tyre drop-off can rapidly compress the gap between the top two.

1. Antonelli (ANT, Mercedes, 55.4%). Positive drivers: FP Quali-Sim Pace Gap (%) (+0.91), Grid x Circuit Overtaking Difficulty (+0.65), FP Quali-Sim Pace (Z-Score) (+0.65). Negative drags: Driver Quali Skill vs Leader (-0.05), Combined Race Rating (Z-Score) (-0.04).
2. Russell (RUS, Mercedes, 25.6%). Positive drivers: Grid x Circuit Overtaking Difficulty (+0.41), Starting Grid Position (+0.40), Starting Grid Offset from Pole (+0.37). Negative drags: FP Quali-Sim Delta vs Teammate (%) (-0.26), Driver Quali Skill vs Leader (-0.09).
3. Leclerc (LEC, Ferrari, 9.9%). Positive drivers: Race Pace Rating vs Leader (+0.52), Recent Quali Form (5-Race EWMA) (+0.38), FP Quali-Sim Pace (Z-Score) (+0.31). Negative drags: FP Long-Run Race Pace Gap (%) (-0.10), Straight-Line Speed Trap (Z-Score) (-0.08).

*Abbreviations: FP: Free Practice (FP1, FP2, or FP3 track sessions); Quali-Sim: Qualifying Simulation (fastest low-fuel single lap during Free Practice); Z-Score: Standardized score relative to the grid mean and standard deviation within the same session; Quali: Qualifying (one-lap shootout setting the starting grid); EWMA: Exponentially Weighted Moving Average (recency-weighted rolling form across recent rounds).*

Full editorial dossier available in [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
