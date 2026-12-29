"""Feature engineering, Dynamic Bayesian State-Space ratings, and checkpoint datasets."""

from f1_predictor.features.bayesian_ratings import (
    JointKalmanPaceModel,
    RegimeResetConfig,
    canonicalize_constructor,
    compute_bayesian_ratings,
    project_season_start_priors,
)
from f1_predictor.features.session_pace import (
    CHECKPOINT_ALLOWED_SESSIONS,
    aggregate_checkpoint_session_signals,
    allowed_sessions_for_checkpoint,
    compute_fuel_corrected_laps,
    detect_rookie_fp_replacements,
    extract_session_pace_features,
    filter_clean_laps,
)

__all__ = [
    "CHECKPOINT_ALLOWED_SESSIONS",
    "JointKalmanPaceModel",
    "RegimeResetConfig",
    "aggregate_checkpoint_session_signals",
    "allowed_sessions_for_checkpoint",
    "canonicalize_constructor",
    "compute_bayesian_ratings",
    "compute_fuel_corrected_laps",
    "detect_rookie_fp_replacements",
    "extract_session_pace_features",
    "filter_clean_laps",
    "project_season_start_priors",
]
