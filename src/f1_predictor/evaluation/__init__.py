"""Strict expanding-window temporal backtesting, ablation studies, & probabilistic metrics."""

from f1_predictor.evaluation.ablation import (
    make_flat_reset_feature_frame,
    run_feature_ablation_suite,
)
from f1_predictor.evaluation.backtest import (
    EvaluationMetrics,
    evaluate_predictions,
    run_expanding_window_backtest,
    summarize_regime_stress_tests,
)

__all__ = [
    "EvaluationMetrics",
    "evaluate_predictions",
    "make_flat_reset_feature_frame",
    "run_expanding_window_backtest",
    "run_feature_ablation_suite",
    "summarize_regime_stress_tests",
]
