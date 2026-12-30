"""Probabilistic listwise F1 prediction models, transfer learning, calibration, & ensembling."""

from f1_predictor.models.baselines import (
    HeuristicListwiseBaseline,
    PlackettLuceConfig,
    PlackettLuceModel,
    TabularFeaturePreprocessor,
    group_softmax,
    make_group_ids,
    select_feature_columns,
)
from f1_predictor.models.calibration import (
    DNFAdjustmentParams,
    DNFProbabilityAdjuster,
    TemperatureScaler,
    compute_ece_and_reliability,
)
from f1_predictor.models.ensemble import (
    CausalLogOpinionEnsemble,
    EnsembleConfig,
    align_oof_predictions,
    build_promotion_decision,
    run_causal_ensemble_backtest,
)
from f1_predictor.models.listwise_gbdt import (
    ListwiseGBDTConfig,
    ListwiseLightGBMModel,
)
from f1_predictor.models.pooled_sprint import (
    PooledTransferConfig,
    build_pooled_sprint_pole_dataset,
    build_pooled_sprint_win_dataset,
    run_pooled_sprint_backtest,
)
from f1_predictor.models.set_ranker import (
    HAS_TORCH,
    NeuralSetRankerModel,
    SetRankerConfig,
)

__all__ = [
    "CausalLogOpinionEnsemble",
    "DNFAdjustmentParams",
    "DNFProbabilityAdjuster",
    "EnsembleConfig",
    "HAS_TORCH",
    "HeuristicListwiseBaseline",
    "ListwiseGBDTConfig",
    "ListwiseLightGBMModel",
    "NeuralSetRankerModel",
    "PlackettLuceConfig",
    "PlackettLuceModel",
    "PooledTransferConfig",
    "SetRankerConfig",
    "TabularFeaturePreprocessor",
    "TemperatureScaler",
    "align_oof_predictions",
    "build_pooled_sprint_pole_dataset",
    "build_pooled_sprint_win_dataset",
    "build_promotion_decision",
    "compute_ece_and_reliability",
    "group_softmax",
    "make_group_ids",
    "run_causal_ensemble_backtest",
    "run_pooled_sprint_backtest",
    "select_feature_columns",
]
