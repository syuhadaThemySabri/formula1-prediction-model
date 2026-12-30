# F1 Prediction Briefing: 2026 Round 2 (Chinese Grand Prix)

- **Session / Target:** `CP-S2_sprint_win` (CP-S2: Sprint Race Winner)
- **Active Model:** `Causal-Ensemble` (22 cars on grid)
- **Weekend Format:** `sprint_qualifying` | **Scenario:** `Baseline (Actual/Forecast)`
- **Probability Sum Check:** `100.00%` | **Top-3 Share:** `98.4%`

## Session Analysis

Over 19 laps (100 km, no mandatory pit stops) at Shanghai, Russell (Mercedes) starts from SP1 as the clear Sprint favorite at 82.9%. Primary pressure comes from teammate Antonelli (9.3%) starting SP2, with Norris (McLaren, 6.2%) leading the chase behind.

Because a Sprint offers zero undercut window, Turn 1 positioning and single-stint tyre management govern the outcome. The top three carry 98.4% of total win probability, leaving limited room for recovery from midfield grid slots unless an early Safety Car compresses the pack.

Model disagreement peaks on Russell (Mercedes), spanning 46.2% to 87.4% (41.2 pp spread). This reflects tension between weekend track position / practice pace and longer-horizon historical race ratings. Tightest consensus sits on Hamilton (Ferrari) within 0.8% to 3.4%.

## Top 10 Contenders

| Rank | Driver | Constructor | Grid | Ensemble % | Fair Odds | Heuristic % | Plackett-Luce % | Listwise-LGBM % | SetRanker % |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | Russell (RUS) | Mercedes | SP1 | 82.9% | 1.21x | 71.8% | 55.6% | 87.4% | 46.2% |
| 2 | Antonelli (ANT) | Mercedes | SP2 | 9.3% | 10.77x | 18.3% | 8.6% | 4.9% | 12.5% |
| 3 | Norris (NOR) | McLaren | SP3 | 6.2% | 16.01x | 7.2% | 10.1% | 4.5% | 19.3% |
| 4 | Hamilton (HAM) | Ferrari | SP4 | 0.7% | 135.51x | 1.8% | 1.3% | 0.8% | 3.4% |
| 5 | Piastri (PIA) | McLaren | SP5 | 0.4% | 236.47x | 0.6% | 3.0% | 0.2% | 4.9% |
| 6 | Leclerc (LEC) | Ferrari | SP6 | 0.3% | 333.19x | 0.3% | 3.4% | 0.6% | 3.8% |
| 7 | Verstappen (VER) | Red Bull Racing | SP8 | 0.1% | 703.00x | 0.0% | 17.8% | 0.9% | 8.1% |
| 8 | Gasly (GAS) | Alpine | SP7 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.0% | 0.2% |
| 9 | Bearman (BEA) | Haas F1 Team | SP9 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.0% | 0.2% |
| 10 | Hadjar (HAD) | Red Bull Racing | SP10 | 0.0% | 10000.00x | 0.0% | 0.0% | 0.1% | 0.4% |

## Key Performance Drivers (Top 3 Contenders)

Russell's margin is anchored primarily by Starting Grid Position (+1.11) and FP Quali-Sim Pace (Z-Score) (+0.86). The main drag on Russell's edge is FP Long-Run Pace (Z-Score) (-0.10). In response, Antonelli stays competitive through Starting Grid Position (+0.85) and FP Quali-Sim Pace (Z-Score) (+0.75), meaning any shift in opening-lap position or early tyre drop-off can rapidly compress the gap between the top two.

1. Russell (RUS, Mercedes, 82.9%). Positive drivers: Starting Grid Position (+1.11), FP Quali-Sim Pace (Z-Score) (+0.86), FP Quali-Sim Gap vs Leader (%) (+0.61). Negative drags: FP Long-Run Pace (Z-Score) (-0.10), Tyre Degradation Slope (s/lap) (-0.07).
2. Antonelli (ANT, Mercedes, 9.3%). Positive drivers: Starting Grid Position (+0.85), FP Quali-Sim Pace (Z-Score) (+0.75), Grid x Circuit Overtaking Difficulty (+0.46). Negative drags: FP Quali-Sim Delta vs Teammate (%) (-0.29), FP Long-Run Pace (Z-Score) (-0.11).
3. Norris (NOR, McLaren, 6.2%). Positive drivers: Starting Grid Position (+0.70), Grid x Circuit Overtaking Difficulty (+0.52), FP Quali-Sim Pace (Z-Score) (+0.47). Negative drags: FP Quali-Sim Pace Gap (%) (-0.09), Driver Quali Skill vs Leader (-0.06).

*Abbreviations: FP: Free Practice (FP1, FP2, or FP3 track sessions); Quali-Sim: Qualifying Simulation (fastest low-fuel single lap during Free Practice); Z-Score: Standardized score relative to the grid mean and standard deviation within the same session; Quali: Qualifying (one-lap shootout setting the starting grid).*

Full editorial dossier available in [report.pdf](report.pdf).

![Prediction Card](prediction_card.png)
