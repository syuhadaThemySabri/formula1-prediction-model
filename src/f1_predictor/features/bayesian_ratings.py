"""Dynamic Bayesian State-Space Rating Engine (Driver vs Constructor Decomposition).

Models each driver-constructor weekend performance observation via a joint linear-Gaussian
Kalman filter with full driver-constructor cross-covariance:

    y_{i,c,t} = theta_driver[i, t] + theta_car[c, t] + eps_{i,c,t}

where ``y_{i,c,t}`` is the negated within-session pace gap (higher = faster, in % pace
relative to the grid median; e.g. ``+0.50`` means 0.50% faster than the median car).

Key SOTA properties:
1. **Strict Causal Snapshot:** Emits PRE-ROUND priors ``(mu_{t|t-1}, sigma_{t|t-1})`` BEFORE
   observing any session of round ``t``, eliminating temporal leakage by construction.
2. **2-Tier Regime-Reset Mechanism** (calibrated to FIA 2027 Regulations):
   - *Major Reset* (``2022``, ``2026``): Strong car shrinkage (``gamma=0.40``) & large
     variance inflation; driver skill persists with minimal decay.
   - *Moderate Powertrain/Energy-Split Reset* (``2027``): Moderate car shrinkage
     (``gamma=0.70``) & elevated variance inflation reflecting the ICE +5% / tiered MGU-K /
     ADUO shift on a continuous chassis architecture.
3. **Robust Huber / Student-t Outlier Guardrail:** Inflates observation variance for large
   residuals (crash, puncture, damaged floor) and wet sessions so chaotic races never
   corrupt latent dry pace estimates.
4. **Canonical Constructor Lineage:** Preserves constructor state across commercial rebrands
   (e.g., Renault -> Alpine, Alfa Romeo -> Kick Sauber -> Audi) while initializing brand-new
   entrants (e.g., Cadillac in 2026) with high prior uncertainty.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable, Mapping, Sequence

import numpy as np
import pandas as pd
from scipy.stats import norm

# Maps historical & 2026-2027 commercial team names to factory/chassis lineage.
_CONSTRUCTOR_LINEAGE_MAP: Mapping[str, str] = {
    "mercedes": "mercedes",
    "ferrari": "ferrari",
    "red bull racing": "red_bull",
    "red bull": "red_bull",
    "mclaren": "mclaren",
    "renault": "alpine",
    "alpine": "alpine",
    "force india": "aston_martin",
    "racing point": "aston_martin",
    "aston martin": "aston_martin",
    "toro rosso": "racing_bulls",
    "alphatauri": "racing_bulls",
    "rb": "racing_bulls",
    "racing bulls": "racing_bulls",
    "sauber": "audi_sauber",
    "alfa romeo": "audi_sauber",
    "alfa romeo racing": "audi_sauber",
    "kick sauber": "audi_sauber",
    "audi": "audi_sauber",
    "williams": "williams",
    "haas f1 team": "haas",
    "haas": "haas",
    "cadillac": "cadillac",
}


def canonicalize_constructor(team_name: object) -> str:
    """Normalize a commercial F1 team name into its persistent constructor lineage key."""
    if team_name is None or (isinstance(team_name, float) and np.isnan(team_name)):
        return "unknown"
    key = str(team_name).strip().lower()
    if not key:
        return "unknown"
    if key in _CONSTRUCTOR_LINEAGE_MAP:
        return _CONSTRUCTOR_LINEAGE_MAP[key]
    for pattern, lineage in _CONSTRUCTOR_LINEAGE_MAP.items():
        if pattern in key:
            return lineage
    return key.replace(" ", "_")


@dataclass(frozen=True)
class RegimeResetConfig:
    """Hyperparameters governing state-space evolution and 2-tier regime resets."""

    major_reset_seasons: frozenset[int] = frozenset({2022, 2026})
    moderate_reset_seasons: frozenset[int] = frozenset({2027})

    # Initial priors for unseen entities (% pace units, centered at 0)
    driver_init_mean: float = -0.15
    driver_init_std: float = 0.55
    car_init_mean: float = 0.0
    car_init_std: float = 1.10

    # Within-season per-round random walk & gentle anchor damping
    driver_round_noise_std: float = 0.045
    car_round_noise_std: float = 0.14
    driver_round_decay: float = 0.996
    car_round_decay: float = 0.992

    # Off-season (year -> year+1) shrinkage & variance inflation
    driver_season_decay: float = 0.96
    driver_season_noise_std: float = 0.09

    car_normal_decay: float = 0.85
    car_normal_noise_std: float = 0.35

    car_moderate_reset_decay: float = 0.70
    car_moderate_reset_noise_std: float = 0.55

    car_major_reset_decay: float = 0.40
    car_major_reset_noise_std: float = 0.90

    # Observation noise & robust Huber/wet variance inflation
    obs_noise_std: float = 0.42
    huber_threshold_pct: float = 0.90
    wet_variance_multiplier: float = 2.0
    proxy_variance_multiplier: float = 1.8
    sprint_variance_multiplier: float = 1.6


class JointKalmanPaceModel:
    """Joint linear-Gaussian state-space model over drivers and constructors."""

    def __init__(self, config: RegimeResetConfig | None = None) -> None:
        self.config = config or RegimeResetConfig()
        self._entity_to_idx: dict[tuple[str, str], int] = {}
        self._idx_to_entity: list[tuple[str, str]] = []
        self._mean = np.zeros(0, dtype=np.float64)
        self._cov = np.zeros((0, 0), dtype=np.float64)
        self._current_season: int | None = None

    def _ensure_entity(self, kind: str, name: str) -> int:
        key = (kind, name)
        if key in self._entity_to_idx:
            return self._entity_to_idx[key]

        idx = len(self._idx_to_entity)
        self._entity_to_idx[key] = idx
        self._idx_to_entity.append(key)

        init_mean = (
            self.config.driver_init_mean if kind == "driver" else self.config.car_init_mean
        )
        init_var = (
            self.config.driver_init_std ** 2 if kind == "driver" else self.config.car_init_std ** 2
        )

        new_mean = np.empty(idx + 1, dtype=np.float64)
        if idx > 0:
            new_mean[:idx] = self._mean
        new_mean[idx] = init_mean

        new_cov = np.zeros((idx + 1, idx + 1), dtype=np.float64)
        if idx > 0:
            new_cov[:idx, :idx] = self._cov
        new_cov[idx, idx] = init_var

        self._mean = new_mean
        self._cov = new_cov
        return idx

    def evolve_for_round(self, season: int) -> None:
        """Advance state priors to a new round (applying off-season / regime reset if new year)."""
        if self._current_season is None:
            self._current_season = season
            return

        n = len(self._idx_to_entity)
        if n == 0:
            self._current_season = season
            return

        if season > self._current_season:
            # Handle multi-year gaps gracefully (e.g. if a season was skipped)
            for yr in range(self._current_season + 1, season + 1):
                self._apply_season_transition(yr)
            self._current_season = season
        else:
            # Standard within-season round-to-round process noise
            f_vec = np.empty(n, dtype=np.float64)
            q_vec = np.empty(n, dtype=np.float64)
            for idx, (kind, _) in enumerate(self._idx_to_entity):
                if kind == "driver":
                    f_vec[idx] = self.config.driver_round_decay
                    q_vec[idx] = self.config.driver_round_noise_std ** 2
                else:
                    f_vec[idx] = self.config.car_round_decay
                    q_vec[idx] = self.config.car_round_noise_std ** 2
            self._mean = f_vec * self._mean
            self._cov = (f_vec[:, None] * self._cov) * f_vec[None, :] + np.diag(q_vec)
            self._cov = 0.5 * (self._cov + self._cov.T)

    def _apply_season_transition(self, target_season: int) -> None:
        """Apply off-season shrinkage and 2-tier regime-reset variance inflation."""
        n = len(self._idx_to_entity)
        if n == 0:
            return

        if target_season in self.config.major_reset_seasons:
            car_decay = self.config.car_major_reset_decay
            car_noise = self.config.car_major_reset_noise_std
        elif target_season in self.config.moderate_reset_seasons:
            car_decay = self.config.car_moderate_reset_decay
            car_noise = self.config.car_moderate_reset_noise_std
        else:
            car_decay = self.config.car_normal_decay
            car_noise = self.config.car_normal_noise_std

        f_vec = np.empty(n, dtype=np.float64)
        q_vec = np.empty(n, dtype=np.float64)
        for idx, (kind, _) in enumerate(self._idx_to_entity):
            if kind == "driver":
                f_vec[idx] = self.config.driver_season_decay
                q_vec[idx] = self.config.driver_season_noise_std ** 2
            else:
                f_vec[idx] = car_decay
                q_vec[idx] = car_noise ** 2

        self._mean = f_vec * self._mean
        self._cov = (f_vec[:, None] * self._cov) * f_vec[None, :] + np.diag(q_vec)
        self._cov = 0.5 * (self._cov + self._cov.T)

    def predict_pair(self, driver: str, constructor: str) -> dict[str, float]:
        """Return causal prior mean & std for ``driver``, ``constructor``, and their sum."""
        d_idx = self._ensure_entity("driver", driver)
        c_idx = self._ensure_entity("car", constructor)

        d_mu = float(self._mean[d_idx])
        c_mu = float(self._mean[c_idx])
        d_var = float(max(self._cov[d_idx, d_idx], 1e-9))
        c_var = float(max(self._cov[c_idx, c_idx], 1e-9))
        dc_cov = float(self._cov[d_idx, c_idx])
        total_var = float(max(d_var + c_var + 2.0 * dc_cov, 1e-9))

        return {
            "driver_mu": d_mu,
            "driver_sigma": float(np.sqrt(d_var)),
            "car_mu": c_mu,
            "car_sigma": float(np.sqrt(c_var)),
            "total_mu": d_mu + c_mu,
            "total_sigma": float(np.sqrt(total_var)),
        }

    def update_observations(
        self,
        observations: Sequence[tuple[str, str, float]],
        *,
        is_wet: bool = False,
        is_proxy: bool = False,
        is_sprint: bool = False,
    ) -> None:
        """Apply simultaneous Joseph-form Kalman update with Huber robust outlier scaling.

        Args:
            observations: Sequence of ``(driver, constructor_lineage, y_pace_advantage)``
                where higher ``y`` means faster relative to the session median (% pace).
            is_wet: Inflates observation variance for wet/low-grip sessions.
            is_proxy: Inflates observation variance when ``y`` comes from rank-based proxy.
            is_sprint: Inflates observation variance for shorter Sprint sessions.
        """
        valid_obs = [
            (drv, car, float(y))
            for drv, car, y in observations
            if drv and car and np.isfinite(y)
        ]
        if len(valid_obs) < 2:
            return

        # Ensure all observed entities exist in the state vector first
        pairs = [
            (self._ensure_entity("driver", drv), self._ensure_entity("car", car), y)
            for drv, car, y in valid_obs
        ]

        n_state = len(self._idx_to_entity)
        n_obs = len(pairs)

        H = np.zeros((n_obs, n_state), dtype=np.float64)
        y_vec = np.empty(n_obs, dtype=np.float64)
        for row_i, (d_idx, c_idx, y_val) in enumerate(pairs):
            H[row_i, d_idx] = 1.0
            H[row_i, c_idx] = 1.0
            y_vec[row_i] = y_val

        # Prior innovation & Huber / Student-t robust variance inflation
        innov = y_vec - H @ self._mean
        base_var = self.config.obs_noise_std ** 2
        if is_wet:
            base_var *= self.config.wet_variance_multiplier
        if is_proxy:
            base_var *= self.config.proxy_variance_multiplier
        if is_sprint:
            base_var *= self.config.sprint_variance_multiplier

        thresh = self.config.huber_threshold_pct
        robust_scale = np.maximum(1.0, (np.abs(innov) / thresh) ** 2)
        R = np.diag(base_var * robust_scale)

        S = H @ self._cov @ H.T + R
        # Solve S^T K^T = H P  =>  K = P H^T S^{-1}
        K = np.linalg.solve(S, H @ self._cov).T

        self._mean = self._mean + K @ innov
        I_KH = np.eye(n_state, dtype=np.float64) - K @ H
        self._cov = I_KH @ self._cov @ I_KH.T + K @ R @ K.T
        self._cov = 0.5 * (self._cov + self._cov.T)


def _rank_to_pace_proxy(positions: pd.Series, scale_pct: float = 0.65) -> pd.Series:
    """Convert finishing positions (1..N) into a zero-centered Gaussian pace proxy (%)."""
    valid = positions.dropna()
    n = len(valid)
    if n < 2:
        return pd.Series(np.nan, index=positions.index, dtype="float64")
    # Higher score = better finish (P1 -> positive, PN -> negative)
    ranks = positions.rank(method="average", ascending=True)
    quantiles = (n + 1.0 - ranks) / (n + 1.0)
    z = norm.ppf(quantiles.clip(1e-4, 1.0 - 1e-4))
    return pd.Series(z * scale_pct, index=positions.index, dtype="float64")


def _extract_centered_pace_obs(
    session_df: pd.DataFrame,
    pace_col: str,
    *,
    allow_rank_fallback: bool = False,
) -> tuple[list[tuple[str, str, float]], bool]:
    """Build zero-centered ``(driver, constructor_lineage, pace_adv)`` observations.

    Returns ``(observations, used_rank_proxy)``.
    """
    if session_df.empty:
        return [], False

    df = session_df.copy()
    df["constructor_lineage"] = df["team_name"].map(canonicalize_constructor)

    pace_vals = pd.to_numeric(df[pace_col], errors="coerce")
    if pace_vals.notna().sum() >= 6:
        # Exclude extreme mechanical limping outliers (> 6% off fastest)
        valid = df.loc[pace_vals.notna() & (pace_vals <= 6.0)].copy()
        if len(valid) >= 4:
            med = float(valid[pace_col].median())
            # Negate so HIGHER = FASTER (% advantage over grid median)
            valid["y_val"] = (med - valid[pace_col]).clip(-3.5, 3.5)
            obs = [
                (str(r.driver), str(r.constructor_lineage), float(r.y_val))
                for r in valid[["driver", "constructor_lineage", "y_val"]].itertuples(index=False)
            ]
            return obs, False

    if not allow_rank_fallback:
        return [], False

    # Warm-start fallback for 2018-2020 races without lap timing: use classified finishers
    finishers = df.loc[(~df["is_dnf"].fillna(False).astype(bool)) & df["position"].notna()].copy()
    if len(finishers) < 4:
        return [], True
    finishers["y_val"] = _rank_to_pace_proxy(finishers["position"])
    obs = [
        (str(r.driver), str(r.constructor_lineage), float(r.y_val))
        for r in finishers[["driver", "constructor_lineage", "y_val"]].itertuples(index=False)
        if np.isfinite(r.y_val)
    ]
    return obs, True


def compute_bayesian_ratings(
    session_pace_df: pd.DataFrame,
    weekend_roster: pd.DataFrame,
    *,
    config: RegimeResetConfig | None = None,
) -> tuple[pd.DataFrame, JointKalmanPaceModel, JointKalmanPaceModel]:
    """Run causal Dynamic Bayesian State-Space ratings chronologically across all rounds.

    For every ``(season, round)`` in chronological order:
    1. Evolves state priors forward (applying 2-tier regime reset on season transitions).
    2. Records **PRE-ROUND** priors ``(mu, sigma)`` for every driver-team in ``weekend_roster``.
    3. Updates the Quali engine using ``Q`` (and ``SQ`` with lower weight if present) and
       updates the Race engine using ``R`` (and ``S`` with lower weight if present).

    Returns:
        ``(ratings_df, quali_model, race_model)`` where ``ratings_df`` is keyed by
        ``(season, round, driver)`` and strictly contains only pre-round prior information.
    """
    cfg = config or RegimeResetConfig()
    quali_model = JointKalmanPaceModel(cfg)
    race_model = JointKalmanPaceModel(cfg)

    if weekend_roster.empty:
        return pd.DataFrame(), quali_model, race_model

    roster = weekend_roster[["season", "round", "driver", "team_name"]].drop_duplicates().copy()
    roster["constructor_lineage"] = roster["team_name"].map(canonicalize_constructor)

    rounds = sorted(
        roster[["season", "round"]].drop_duplicates().itertuples(index=False, name=None)
    )

    records: list[dict] = []
    for season, round_num in rounds:
        season_int, round_int = int(season), int(round_num)

        # 1. Evolve priors to this round (applies 2-tier reset if entering a new season)
        quali_model.evolve_for_round(season_int)
        race_model.evolve_for_round(season_int)

        # 2. Emit STRICTLY CAUSAL pre-round priors BEFORE seeing round (season, round)
        rnd_roster = roster.loc[
            (roster["season"] == season_int) & (roster["round"] == round_int)
        ]
        for row in rnd_roster.itertuples(index=False):
            q_pred = quali_model.predict_pair(str(row.driver), str(row.constructor_lineage))
            r_pred = race_model.predict_pair(str(row.driver), str(row.constructor_lineage))
            records.append(
                {
                    "season": season_int,
                    "round": round_int,
                    "driver": str(row.driver),
                    "team_name": str(row.team_name),
                    "constructor_lineage": str(row.constructor_lineage),
                    "driver_quali_mu": q_pred["driver_mu"],
                    "driver_quali_sigma": q_pred["driver_sigma"],
                    "car_quali_mu": q_pred["car_mu"],
                    "car_quali_sigma": q_pred["car_sigma"],
                    "total_quali_mu": q_pred["total_mu"],
                    "total_quali_sigma": q_pred["total_sigma"],
                    "driver_race_mu": r_pred["driver_mu"],
                    "driver_race_sigma": r_pred["driver_sigma"],
                    "car_race_mu": r_pred["car_mu"],
                    "car_race_sigma": r_pred["car_sigma"],
                    "total_race_mu": r_pred["total_mu"],
                    "total_race_sigma": r_pred["total_sigma"],
                }
            )

        # 3. Post-round posterior updates using completed sessions of THIS round
        if session_pace_df.empty:
            continue

        rnd_pace = session_pace_df.loc[
            (session_pace_df["season"] == season_int)
            & (session_pace_df["round"] == round_int)
        ]
        if rnd_pace.empty:
            continue

        # Update Quali engine: Sprint Qualifying (lower weight) then Main Qualifying
        for ses_type, is_sp in (("SQ", True), ("Q", False)):
            sub = rnd_pace.loc[rnd_pace["session_type"] == ses_type]
            if sub.empty:
                continue
            obs, is_proxy = _extract_centered_pace_obs(
                sub, "best_lap_gap_pct", allow_rank_fallback=False
            )
            is_wet = bool(sub["is_wet_session"].fillna(False).any())
            quali_model.update_observations(
                obs, is_wet=is_wet, is_proxy=is_proxy, is_sprint=is_sp
            )

        # Update Race engine: Sprint Race (lower weight) then Main Race
        for ses_type, is_sp in (("S", True), ("R", False)):
            sub = rnd_pace.loc[rnd_pace["session_type"] == ses_type]
            if sub.empty:
                continue
            obs, is_proxy = _extract_centered_pace_obs(
                sub, "long_run_gap_pct", allow_rank_fallback=True
            )
            is_wet = bool(sub["is_wet_session"].fillna(False).any())
            race_model.update_observations(
                obs, is_wet=is_wet, is_proxy=is_proxy, is_sprint=is_sp
            )

    ratings_df = pd.DataFrame(records)
    if ratings_df.empty:
        return ratings_df, quali_model, race_model

    # Add within-round relative Bayesian advantage (z-score & rank across active grid)
    grp = ratings_df.groupby(["season", "round"])
    for col in ("total_quali_mu", "total_race_mu", "car_quali_mu", "car_race_mu"):
        mean_col = grp[col].transform("mean")
        std_col = grp[col].transform("std").replace(0.0, np.nan)
        ratings_df[f"{col}_zscore"] = ((ratings_df[col] - mean_col) / std_col).fillna(0.0)

    return ratings_df, quali_model, race_model


def project_season_start_priors(
    quali_model: JointKalmanPaceModel,
    race_model: JointKalmanPaceModel,
    target_season: int,
    lineup: Iterable[tuple[str, str]],
) -> pd.DataFrame:
    """Project causal Round 1 priors for a future season (e.g. 2027 Moderate Reset).

    Creates non-mutating copies of ``quali_model`` and ``race_model``, evolves them
    into ``target_season`` (applying any configured regime reset), and returns the
    projected driver & constructor ratings table.
    """
    import copy

    q_copy = copy.deepcopy(quali_model)
    r_copy = copy.deepcopy(race_model)
    q_copy.evolve_for_round(target_season)
    r_copy.evolve_for_round(target_season)

    rows = []
    for driver, team_name in lineup:
        lineage = canonicalize_constructor(team_name)
        qp = q_copy.predict_pair(driver, lineage)
        rp = r_copy.predict_pair(driver, lineage)
        rows.append(
            {
                "season": target_season,
                "round": 1,
                "driver": driver,
                "team_name": team_name,
                "constructor_lineage": lineage,
                "driver_quali_mu": qp["driver_mu"],
                "driver_quali_sigma": qp["driver_sigma"],
                "car_quali_mu": qp["car_mu"],
                "car_quali_sigma": qp["car_sigma"],
                "total_quali_mu": qp["total_mu"],
                "total_quali_sigma": qp["total_sigma"],
                "driver_race_mu": rp["driver_mu"],
                "driver_race_sigma": rp["driver_sigma"],
                "car_race_mu": rp["car_mu"],
                "car_race_sigma": rp["car_sigma"],
                "total_race_mu": rp["total_mu"],
                "total_race_sigma": rp["total_sigma"],
            }
        )
    return pd.DataFrame(rows).sort_values("total_race_mu", ascending=False).reset_index(drop=True)
