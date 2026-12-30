"""Vectorized Monte Carlo Pit Stop, Tyre Stint, and Lap-by-Lap Race Strategy Simulator.

Optimizes FIA-legal dry and wet race strategies (1-Stop vs 2-Stop, compound sequence,
and exact degradation-crossover pit windows), projects lap-by-lap race pace curves,
and runs vectorized Monte Carlo race simulations to produce physics-grounded win
probabilities (``prob_strategy_sim``) that can feed back into the causal ensemble.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Mapping, Sequence

import numpy as np
import pandas as pd

from f1_predictor.strategy.quali_time import QualiTimePredictionSummary
from f1_predictor.strategy.tyre_pace import (
    CircuitPhysicsProfile,
    CompoundModel,
    DriverTyreProfile,
    StintSpec,
    WeekendPhysicsBundle,
    predict_lap_time_curve,
)

# FIA-legal dry strategy candidate templates (at least 2 distinct dry compounds)
DRY_STRATEGY_TEMPLATES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("1-Stop: M -> H", ("MEDIUM", "HARD")),
    ("1-Stop: S -> H", ("SOFT", "HARD")),
    ("1-Stop: H -> M", ("HARD", "MEDIUM")),
    ("1-Stop: S -> M", ("SOFT", "MEDIUM")),
    ("2-Stop: M -> H -> M", ("MEDIUM", "HARD", "MEDIUM")),
    ("2-Stop: S -> M -> H", ("SOFT", "MEDIUM", "HARD")),
    ("2-Stop: M -> H -> H", ("MEDIUM", "HARD", "HARD")),
    ("2-Stop: S -> M -> M", ("SOFT", "MEDIUM", "MEDIUM")),
)


@dataclass(frozen=True)
class OptimizedStrategyPlan:
    """Optimized stint boundaries, pit windows, and total time for one strategy template."""

    strategy_name: str
    num_stops: int
    compounds_seq: tuple[str, ...]
    stints: tuple[StintSpec, ...]
    optimal_pit_laps: tuple[int, ...]
    pit_windows: tuple[tuple[int, int], ...]
    pit_window_label: str
    expected_race_time_sec: float
    sc_saving_sec: float
    used_tyre_penalty_sec: float


@dataclass
class RaceStrategyForecast:
    """Complete strategy, pit window, lap-by-lap pace, and Monte Carlo simulation output."""

    season: int
    round_number: int
    event_name: str
    is_wet: bool
    physics: CircuitPhysicsProfile
    compounds: dict[str, CompoundModel]
    circuit_strategies: pd.DataFrame
    strategy_plans: list[OptimizedStrategyPlan]
    driver_strategies: pd.DataFrame
    lap_pace_traces: pd.DataFrame
    quali_summary: QualiTimePredictionSummary | None = None


def _stint_cost_sec(
    c_mod: CompoundModel,
    length: int,
    deg_mult: float,
    is_first_stint: bool,
) -> float:
    """Closed-form sum of compound offset + linear/quadratic deg + cliff + warmup for one stint."""
    if length <= 0:
        return 1e6
    k = float(length)
    # Sum_{j=0}^{L-1} j = L*(L-1)/2; Sum_{j=0}^{L-1} j^2 = (L-1)*L*(2L-1)/6
    sum_age = 0.5 * k * (k - 1.0)
    sum_age2 = (k - 1.0) * k * (2.0 * k - 1.0) / 6.0
    cost = (
        k * c_mod.pace_offset_sec
        + deg_mult * (c_mod.deg_linear_sec_per_lap * sum_age + c_mod.deg_quadratic_sec_per_lap2 * sum_age2)
    )
    if length > c_mod.max_stint_laps:
        over = length - c_mod.max_stint_laps
        # Sum_{u=1}^{over} (0.14*u + 0.015*u^2)
        s1 = 0.5 * over * (over + 1.0)
        s2 = over * (over + 1.0) * (2.0 * over + 1.0) / 6.0
        cost += 0.14 * s1 + 0.015 * s2
    if not is_first_stint:
        cost += c_mod.warm_up_penalty_sec
    return float(cost)


def _fresh_tyre_penalty(compounds_seq: Sequence[str], fresh_sets: Mapping[str, int] | None) -> float:
    """Small penalty when a strategy demands more fresh sets of a compound than remain available."""
    if not fresh_sets:
        return 0.0
    needed: dict[str, int] = {}
    for c in compounds_seq:
        needed[c] = needed.get(c, 0) + 1
    pen = 0.0
    for c, count in needed.items():
        avail = int(fresh_sets.get(c, 1))
        if count > avail:
            pen += 0.42 * (count - avail)
    return float(pen)


def optimize_strategy_stints(
    *,
    strategy_name: str,
    compounds_seq: tuple[str, ...],
    physics: CircuitPhysicsProfile,
    compounds: Mapping[str, CompoundModel],
    deg_multiplier: float = 1.0,
    team_pit_delta_sec: float = 0.0,
    base_pace_delta_sec: float = 0.0,
    grid_position: int = 1,
    fresh_sets: Mapping[str, int] | None = None,
) -> OptimizedStrategyPlan:
    """Find optimal pit lap(s) and degradation-crossover pit windows for a compound sequence."""
    n_laps = physics.race_laps
    num_stops = len(compounds_seq) - 1
    pit_cost = physics.pit_lane_loss_sec + team_pit_delta_sec
    # Constant race baseline (independent of stint split)
    fuel_sum = 0.5 * n_laps * (n_laps - 1.0) * physics.fuel_burn_sec_per_lap
    lap1_pen = 3.2 + 0.18 * (grid_position - 1)
    base_total = (
        n_laps * (physics.base_race_lap_sec + base_pace_delta_sec)
        + fuel_sum
        + lap1_pen
        + num_stops * pit_cost
    )
    used_pen = _fresh_tyre_penalty(compounds_seq, fresh_sets)

    min_stint = max(6, int(round(n_laps * 0.12)))

    if num_stops == 1:
        c1, c2 = compounds[compounds_seq[0]], compounds[compounds_seq[1]]
        laps_grid = np.arange(min_stint, n_laps - min_stint + 1)
        costs = np.array(
            [
                _stint_cost_sec(c1, int(p), deg_multiplier, is_first_stint=True)
                + _stint_cost_sec(c2, int(n_laps - p), deg_multiplier, is_first_stint=False)
                for p in laps_grid
            ],
            dtype=float,
        )
        best_i = int(np.argmin(costs))
        best_p = int(laps_grid[best_i])
        best_cost = float(costs[best_i])
        # Pit window: laps within +0.55s of optimum
        near = laps_grid[costs <= best_cost + 0.55]
        w_lo = int(near.min()) if len(near) else max(min_stint, best_p - 2)
        w_hi = int(near.max()) if len(near) else min(n_laps - min_stint, best_p + 2)
        # Keep window visually readable (at least 3 laps wide)
        if w_hi - w_lo < 3:
            w_lo = max(min_stint, best_p - 2)
            w_hi = min(n_laps - min_stint, best_p + 2)
        stints = (
            StintSpec(compounds_seq[0], 1, best_p),
            StintSpec(compounds_seq[1], best_p + 1, n_laps),
        )
        pit_laps = (best_p,)
        windows = ((w_lo, w_hi),)
        win_lbl = f"Lap {w_lo}-{w_hi}"
    else:
        # 2-Stop optimization over (p1, p2) with step=2 then local refine
        c1, c2, c3 = compounds[compounds_seq[0]], compounds[compounds_seq[1]], compounds[compounds_seq[2]]
        best_cost = float("inf")
        best_pair = (max(min_stint, n_laps // 3), max(2 * min_stint, (2 * n_laps) // 3))
        candidates: list[tuple[int, int, float]] = []
        for p1 in range(min_stint, n_laps - 2 * min_stint + 1, 2):
            c1_val = _stint_cost_sec(c1, p1, deg_multiplier, is_first_stint=True)
            for p2 in range(p1 + min_stint, n_laps - min_stint + 1, 2):
                val = (
                    c1_val
                    + _stint_cost_sec(c2, p2 - p1, deg_multiplier, is_first_stint=False)
                    + _stint_cost_sec(c3, n_laps - p2, deg_multiplier, is_first_stint=False)
                )
                candidates.append((p1, p2, val))
                if val < best_cost:
                    best_cost = val
                    best_pair = (p1, p2)
        # Fine 1-lap local refinement around best_pair
        bp1, bp2 = best_pair
        for p1 in range(max(min_stint, bp1 - 2), min(n_laps - 2 * min_stint, bp1 + 2) + 1):
            c1_val = _stint_cost_sec(c1, p1, deg_multiplier, is_first_stint=True)
            for p2 in range(max(p1 + min_stint, bp2 - 2), min(n_laps - min_stint, bp2 + 2) + 1):
                val = (
                    c1_val
                    + _stint_cost_sec(c2, p2 - p1, deg_multiplier, is_first_stint=False)
                    + _stint_cost_sec(c3, n_laps - p2, deg_multiplier, is_first_stint=False)
                )
                candidates.append((p1, p2, val))
                if val < best_cost:
                    best_cost = val
                    best_pair = (p1, p2)

        bp1, bp2 = best_pair
        near_p1 = [p1 for p1, p2, v in candidates if v <= best_cost + 0.65]
        near_p2 = [p2 for p1, p2, v in candidates if v <= best_cost + 0.65]
        w1_lo = max(min_stint, min(near_p1) if near_p1 else bp1 - 2)
        w1_hi = min(bp2 - min_stint, max(near_p1) if near_p1 else bp1 + 2)
        w2_lo = max(bp1 + min_stint, min(near_p2) if near_p2 else bp2 - 2)
        w2_hi = min(n_laps - min_stint, max(near_p2) if near_p2 else bp2 + 2)
        # Clamp window span to <= 6 laps so it stays actionable
        w1_lo, w1_hi = max(w1_lo, bp1 - 3), min(w1_hi, bp1 + 3)
        w2_lo, w2_hi = max(w2_lo, bp2 - 3), min(w2_hi, bp2 + 3)

        stints = (
            StintSpec(compounds_seq[0], 1, bp1),
            StintSpec(compounds_seq[1], bp1 + 1, bp2),
            StintSpec(compounds_seq[2], bp2 + 1, n_laps),
        )
        pit_laps = (bp1, bp2)
        windows = ((w1_lo, w1_hi), (w2_lo, w2_hi))
        win_lbl = f"Lap {w1_lo}-{w1_hi} & {w2_lo}-{w2_hi}"

    total_time = base_total + best_cost + used_pen
    # Expected time saved if 1 Safety Car/VSC occurs near a pit stop (2-stop captures SC more often)
    sc_saving = (physics.pit_lane_loss_sec - physics.sc_pit_lane_loss_sec) * (
        0.55 if num_stops == 1 else 0.80
    )

    return OptimizedStrategyPlan(
        strategy_name=strategy_name,
        num_stops=num_stops,
        compounds_seq=compounds_seq,
        stints=stints,
        optimal_pit_laps=pit_laps,
        pit_windows=windows,
        pit_window_label=win_lbl,
        expected_race_time_sec=round(float(total_time), 2),
        sc_saving_sec=round(float(sc_saving), 2),
        used_tyre_penalty_sec=round(float(used_pen), 2),
    )


def _build_wet_plan(
    physics: CircuitPhysicsProfile,
    deg_multiplier: float,
    team_pit_delta_sec: float,
    base_pace_delta_sec: float,
    grid_position: int,
) -> OptimizedStrategyPlan:
    n_laps = physics.race_laps
    p1 = max(10, int(round(n_laps * 0.48)))
    fuel_sum = 0.5 * n_laps * (n_laps - 1.0) * physics.fuel_burn_sec_per_lap
    lap1_pen = 3.8 + 0.22 * (grid_position - 1)
    # Wet laps are ~7.5% slower than dry base lap
    total_time = (
        n_laps * (physics.base_race_lap_sec * 1.075 + base_pace_delta_sec)
        + fuel_sum
        + lap1_pen
        + physics.pit_lane_loss_sec
        + team_pit_delta_sec
        + deg_multiplier * 12.0
    )
    return OptimizedStrategyPlan(
        strategy_name="Wet 1-Stop: I -> I",
        num_stops=1,
        compounds_seq=("INTERMEDIATE", "INTERMEDIATE"),
        stints=(StintSpec("INTERMEDIATE", 1, p1), StintSpec("INTERMEDIATE", p1 + 1, n_laps)),
        optimal_pit_laps=(p1,),
        pit_windows=((max(8, p1 - 4), min(n_laps - 8, p1 + 4)),),
        pit_window_label=f"Lap {max(8, p1 - 4)}-{min(n_laps - 8, p1 + 4)}",
        expected_race_time_sec=round(float(total_time), 2),
        sc_saving_sec=round(float((physics.pit_lane_loss_sec - physics.sc_pit_lane_loss_sec) * 0.65), 2),
        used_tyre_penalty_sec=0.0,
    )


def simulate_race_strategy(
    bundle: WeekendPhysicsBundle,
    *,
    quali_summary: QualiTimePredictionSummary | None = None,
    n_sims: int = 1200,
    seed: int = 42,
) -> RaceStrategyForecast:
    """Optimize circuit & per-driver pit strategies and run vectorized Monte Carlo race simulations."""
    physics = bundle.physics
    compounds = bundle.compounds
    drivers = bundle.drivers
    n_drv = len(drivers)

    # 1. Circuit reference strategy comparison (for a reference front-running car)
    if bundle.is_wet:
        ref_plans = [
            _build_wet_plan(physics, 1.0, 0.0, 0.0, 1),
        ]
    else:
        ref_plans = [
            optimize_strategy_stints(
                strategy_name=sname,
                compounds_seq=seq,
                physics=physics,
                compounds=compounds,
                deg_multiplier=1.0,
                team_pit_delta_sec=0.0,
                base_pace_delta_sec=0.0,
                grid_position=1,
                fresh_sets=None,
            )
            for sname, seq in DRY_STRATEGY_TEMPLATES
        ]
        ref_plans.sort(key=lambda p: p.expected_race_time_sec)

    best_ref_time = ref_plans[0].expected_race_time_sec
    circ_rows = []
    for rank_i, p in enumerate(ref_plans, start=1):
        circ_rows.append(
            {
                "rank": rank_i,
                "strategy_name": p.strategy_name,
                "num_stops": p.num_stops,
                "compounds": " -> ".join(c[0] for c in p.compounds_seq),
                "pit_window": p.pit_window_label,
                "optimal_pit_laps": ", ".join(str(x) for x in p.optimal_pit_laps),
                "expected_race_time_sec": p.expected_race_time_sec,
                "delta_to_best_sec": round(p.expected_race_time_sec - best_ref_time, 2),
                "sc_saving_sec": p.sc_saving_sec,
            }
        )
    circuit_strategies_df = pd.DataFrame(circ_rows)

    # 2. Per-driver optimal strategy (accounting for individual deg_multiplier, team pit delta & fresh tyres)
    drv_plans: list[OptimizedStrategyPlan] = []
    alt_deltas: list[float] = []
    for d in drivers:
        if bundle.is_wet:
            best_p = _build_wet_plan(physics, d.deg_multiplier, d.team_pit_delta_sec, d.base_pace_delta_sec, d.grid_position)
            alt_gap = 0.0
        else:
            cand_plans = [
                optimize_strategy_stints(
                    strategy_name=sname,
                    compounds_seq=seq,
                    physics=physics,
                    compounds=compounds,
                    deg_multiplier=d.deg_multiplier,
                    team_pit_delta_sec=d.team_pit_delta_sec,
                    base_pace_delta_sec=d.base_pace_delta_sec,
                    grid_position=d.grid_position,
                    fresh_sets=d.fresh_sets_remaining,
                )
                for sname, seq in DRY_STRATEGY_TEMPLATES
            ]
            cand_plans.sort(key=lambda p: p.expected_race_time_sec)
            best_p = cand_plans[0]
            # Delta between best 1-stop and best 2-stop for this driver
            one_stops = [p.expected_race_time_sec for p in cand_plans if p.num_stops == 1]
            two_stops = [p.expected_race_time_sec for p in cand_plans if p.num_stops == 2]
            alt_gap = (min(two_stops) - min(one_stops)) if (one_stops and two_stops) else 0.0
        drv_plans.append(best_p)
        alt_deltas.append(round(float(alt_gap), 2))

    # 3. Vectorized Monte Carlo Race Simulation (N_sims x N_drivers)
    rng = np.random.default_rng(seed + bundle.season * 100 + bundle.round_number)
    base_times = np.array([p.expected_race_time_sec for p in drv_plans], dtype=float)
    grids = np.array([d.grid_position for d in drivers], dtype=float)
    dnf_probs = np.array([d.dnf_prob for d in drivers], dtype=float)
    num_stops_arr = np.array([p.num_stops for p in drv_plans], dtype=float)

    # Traffic / dirty-air penalty scaled by starting grid and circuit overtaking difficulty (1..5)
    # At Monaco (5), starting P6 costs much more dirty-air time than at Shanghai/Monza (2)
    ot_scale = float(np.clip((physics.overtaking_difficulty_score - 1.5) / 2.5, 0.25, 1.5))
    dirty_air_base = np.log1p(np.maximum(0.0, grids - 1.0)) * (4.2 * ot_scale)

    # Mean expected race time including dirty air
    mean_race_time = base_times + dirty_air_base

    # Simulate across n_sims rollouts
    # (a) Race-day pace & tyre-wear uncertainty per driver (~0.16 s/lap across N laps -> ~9s std)
    pace_std = np.sqrt(physics.race_laps) * (1.28 if not bundle.is_wet else 1.85)
    pace_noise = rng.normal(0.0, pace_std, size=(n_sims, n_drv))

    # (b) Turn-1 / launch variance (bigger spread in midfield & wet races)
    start_noise = rng.normal(0.0, 2.2 if not bundle.is_wet else 3.4, size=(n_sims, n_drv))

    # (c) Pit stop execution hiccup (occasional slow stop +3..+7s with 6% prob per stop)
    slow_stop_hit = rng.random((n_sims, n_drv)) < (0.055 * num_stops_arr[None, :])
    slow_stop_pen = slow_stop_hit * rng.uniform(2.5, 7.5, size=(n_sims, n_drv))

    # (d) Stochastic Safety Car / VSC event compresses gaps & rewards opportunistic pit timing
    sc_occurs = rng.random((n_sims, 1)) < physics.sc_vsc_race_prob
    # When SC occurs, gaps accumulated in first half are compressed by ~55%
    sc_compression = np.where(sc_occurs, 0.45, 1.0)
    sc_lucky_pit = np.where(
        sc_occurs & (rng.random((n_sims, n_drv)) < 0.28),
        -(physics.pit_lane_loss_sec - physics.sc_pit_lane_loss_sec) * 0.65,
        0.0,
    )

    rel_mean = mean_race_time - float(np.min(mean_race_time))
    sim_times = (
        rel_mean[None, :] * sc_compression
        + pace_noise
        + start_noise
        + slow_stop_pen
        + sc_lucky_pit
    )

    # (e) DNF draws (DNF cars get +1e6 seconds so they cannot win or podium)
    dnf_hits = rng.random((n_sims, n_drv)) < dnf_probs[None, :]
    # Guard against the ultra-rare case where every car DNFs in a sim
    all_dnf = dnf_hits.all(axis=1)
    if all_dnf.any():
        dnf_hits[all_dnf, 0] = False
    sim_times = np.where(dnf_hits, sim_times + 1e6, sim_times)

    # Rank finishes per simulation (0 = P1 winner)
    order = np.argsort(sim_times, axis=1)
    ranks = np.empty_like(order)
    row_idx = np.arange(n_sims)[:, None]
    ranks[row_idx, order] = np.arange(n_drv)[None, :]

    win_counts = (ranks == 0).sum(axis=0).astype(float)
    podium_counts = (ranks < 3).sum(axis=0).astype(float)
    # Light Laplace smoothing so zero-count backmarkers remain strictly positive for log-opinion pool
    win_probs = (win_counts + 0.08) / (n_sims + 0.08 * n_drv)
    win_probs = win_probs / win_probs.sum()
    podium_probs = podium_counts / float(n_sims)
    exp_finish = (ranks + 1).mean(axis=0)

    best_expected = float(np.min(mean_race_time))
    drv_rows = []
    for i, (d, p) in enumerate(zip(drivers, drv_plans)):
        fs = d.fresh_sets_remaining
        fresh_lbl = f"{fs.get('HARD', 0)}H / {fs.get('MEDIUM', 0)}M / {fs.get('SOFT', 0)}S"
        drv_rows.append(
            {
                "driver": d.driver,
                "team_name": d.team_name,
                "grid_position": d.grid_position,
                "recommended_strategy": p.strategy_name,
                "num_stops": p.num_stops,
                "pit_window": p.pit_window_label,
                "optimal_pit_laps": ", ".join(str(x) for x in p.optimal_pit_laps),
                "fresh_tyres_remaining": fresh_lbl,
                "fresh_hard_medium_sets": int(fs.get("HARD", 0) + fs.get("MEDIUM", 0)),
                "deg_multiplier": d.deg_multiplier,
                "team_pit_delta_sec": d.team_pit_delta_sec,
                "base_pace_delta_sec": d.base_pace_delta_sec,
                "expected_race_time_sec": round(float(mean_race_time[i]), 2),
                "sim_race_time_gap_sec": round(float(mean_race_time[i] - best_expected), 2),
                "two_stop_minus_one_stop_sec": alt_deltas[i],
                "prob_strategy_sim": round(float(win_probs[i]), 6),
                "podium_prob_sim": round(float(podium_probs[i]), 4),
                "expected_finish_pos_sim": round(float(exp_finish[i]), 2),
            }
        )
    driver_strategies_df = (
        pd.DataFrame(drv_rows)
        .sort_values("prob_strategy_sim", ascending=False)
        .reset_index(drop=True)
    )

    # 4. Generate lap-by-lap pace curves for Top-6 contenders (for charts & inspection)
    top6_drivers = driver_strategies_df["driver"].head(6).tolist()
    drv_map = {d.driver: (d, p) for d, p in zip(drivers, drv_plans)}
    trace_frames: list[pd.DataFrame] = []
    if not bundle.is_wet:
        for drv_code in top6_drivers:
            d_prof, d_plan = drv_map[drv_code]
            curve = predict_lap_time_curve(
                physics=physics,
                compounds=compounds,
                driver_profile=d_prof,
                stints=d_plan.stints,
                include_pit_loss=True,
            )
            trace_frames.append(curve)
    lap_pace_traces = pd.concat(trace_frames, ignore_index=True) if trace_frames else pd.DataFrame()

    return RaceStrategyForecast(
        season=bundle.season,
        round_number=bundle.round_number,
        event_name=bundle.event_name,
        is_wet=bundle.is_wet,
        physics=physics,
        compounds=compounds,
        circuit_strategies=circuit_strategies_df,
        strategy_plans=ref_plans,
        driver_strategies=driver_strategies_df,
        lap_pace_traces=lap_pace_traces,
        quali_summary=quali_summary,
    )
