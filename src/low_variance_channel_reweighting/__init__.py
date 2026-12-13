"""Low-variance channel reweighting for fixed-reference anomaly scores."""

from .scoring import SquaredResidualScore, fixed_squared_l2_score, weighted_squared_residual
from .weighting import (
    DEFAULT_EPSILON,
    DEFAULT_SELECTED_RATIO,
    VectorStatistics,
    build_vector_statistics,
    log_logistic_weights_from_variance,
)

__all__ = [
    "DEFAULT_EPSILON",
    "DEFAULT_SELECTED_RATIO",
    "SquaredResidualScore",
    "VectorStatistics",
    "build_vector_statistics",
    "fixed_squared_l2_score",
    "log_logistic_weights_from_variance",
    "weighted_squared_residual",
]
