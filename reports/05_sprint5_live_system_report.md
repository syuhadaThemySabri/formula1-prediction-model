# Sprint 5 Report: Live 2027 Inference CLI, What-If Simulator, Prediction Cards & Portfolio Finalization

**Date:** December 2026  
**Scope:** Phase 5 — Production Live 2027 Inference CLI (`src/f1_predictor/predict_2027.py`), Automated Visual Prediction Cards & TreeSHAP Briefings (`src/f1_predictor/reporting.py`), Editable 2027 22-Car Roster (`data/external/lineup_2027.csv`), Live Sprint Weekend Replay & What-If Grid Penalty / Wet Simulator, Executed Showcase Notebook 05 (`notebooks/05_live_2027_inference_showcase.ipynb`), and Final Portfolio README Polish.  
**Verification:** **55/55** automated unit, anti-leakage, mathematical-invariant, and end-to-end CLI tests passing (`pytest -v`).

---

## 1. Operational Architecture for the 2027 F1 Season

Sprint 5 completes the transition from validated research models to a **single-command weekly production workflow** for the 2027 season:

1. **`--mode pre-season-2027` (Pre-Season / Pre-FP1 Forecast):**
   - Loads cached end-of-2026 Bayesian Kalman state (`models/bayesian_state_2026.pkl`), applies the official **2027 Moderate Powertrain/Energy-Split Reset** (`car_decay=0.70`, `car_noise_std=0.55`), joins `data/external/lineup_2027.csv` (22 cars / 11 teams) + `data/external/circuits.csv`, and predicts both **Main Pole (`CP-0`)** and **Main Race Winner (`CP-0`)** in `< 2` seconds.
2. **`--mode live` (Weekly Live 2027 Automation):**
   - Incrementally ingests newly completed sessions (`ingest_seasons`), updates Bayesian state & Gold Checkpoint Feature Store (`build_and_save_feature_store`), auto-detects the latest completed checkpoint (`CP-0 → CP-S1 → CP-S2 → CP-Q → CP-R`), runs the promoted **Sprint 4 Causal-Ensemble**, and exports a complete prediction card folder (`predictions.csv`, `predictions.json`, `race_card.md`, `prediction_card.png`).
3. **`--mode replay` + Live What-If Overrides (`--grid-penalty`, `--force-wet`):**
   - Supports full-weekend checkpoint progression replay (`--task all`) and live counterfactual simulations (PU/gearbox grid penalties & wet-weather overrides), automatically recomputing non-linear `grid_x_overtaking_diff` and `grid_x_overtaking_x_wet` interactions on the fly.

---

## 2. Official 2027 Round 1 Dry-Run Forecast (Australian Grand Prix, 22 Cars / 11 Teams)

Generated via `.\.venv\Scripts\python.exe -m f1_predictor.predict_2027 --mode pre-season-2027 --round 1 --event "Australian Grand Prix"`:

### Top-8 Contenders — Main Pole & Main Race Winner (`CP-0` Post-2027 Moderate Reset)

| Rank | Driver | Team | Main Pole (`CP-0`) | Main Race Win (`CP-0`) | Implied Fair Odds (Win) |
| :---: | :---: | :--- | :---: | :---: | :---: |
| 1 | **VER** | Red Bull Racing | **22.6%** | **36.6%** | `2.73x` |
| 2 | **ANT** | Mercedes | **17.2%** | **19.6%** | `5.10x` |
| 3 | **RUS** | Mercedes | **18.0%** | **9.1%** | `10.99x` |
| 4 | **NOR** | McLaren | **11.5%** | **8.9%** | `11.24x` |
| 5 | **LEC** | Ferrari | **5.7%** | **7.0%** | `14.29x` |
| 6 | **HAD** | Red Bull Racing | **9.2%** | **5.9%** | `16.95x` |
| 7 | **PIA** | McLaren | **5.4%** | **5.3%** | `18.87x` |
| 8 | **HAM** | Ferrari | **3.4%** | **4.2%** | `23.81x` |

*Notice how the 2027 Moderate Powertrain Reset prevents overconfident lock-in (`Top-3` combined Main Pole share = `57.8%`, Main Win share = `65.3%`), leaving healthy calibrated probability mass for Red Bull, Mercedes, McLaren, and Ferrari until live 2027 FP1/Qualifying pace arrives.*

![2027 Round 1 Australian GP Prediction Card](predictions/2027_R01_CP-0_main_win/prediction_card.png)

---

## 3. End-to-End Verification Summary (All 5 Sprints Complete)

| Phase / Sprint | Core Modules Built | Executed Notebook | Exported Outputs | Test Verification |
| :--- | :--- | :--- | :--- | :--- |
| **Sprint 1** | `data/{schema,ingest,openf1_fallback}.py` | `01_eda_data_audit.ipynb` | 6 PNG + 8 CSV (`01_eda/`) | 29 ingestion/schema tests |
| **Sprint 2** | `features/{session_pace,bayesian_ratings,build_dataset}.py` | `02_bayesian_ratings_validation.ipynb` | 5 PNG + 7 CSV (`02_bayesian_features/`) | 10 Bayesian + anti-leakage tests |
| **Sprint 3** | `models/{baselines,listwise_gbdt,calibration}.py`, `evaluation/backtest.py` | `03_modeling_backtest_shap.ipynb` | 9 PNG + 12 CSV (`03_modeling_backtest/`) | 5 modeling/SHAP/backtest tests |
| **Sprint 4** | `models/{set_ranker,pooled_sprint,ensemble}.py`, `evaluation/ablation.py` | `04_neural_set_ranker_ensemble_ablation.ipynb` | 7 PNG + 9 CSV (`04_neural_ensemble_ablation/`) | 5 gradient/equivariance/ensemble tests |
| **Sprint 5** | `predict_2027.py`, `reporting.py`, `data/external/lineup_2027.csv` | `05_live_2027_inference_showcase.ipynb` | 3 PNG + 5 CSV (`05_live_2027_demo/`) + live race cards (`reports/predictions/`) | 4 live CLI/What-If/2027 dry-run tests |
| **Total** | **16 production modules** | **5 fully executed notebooks (0 errors)** | **30 PNG + 41 CSV + live race cards** | **55/55 pytest PASSED** |
