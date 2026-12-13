"""Population statistics and Log-Logistic weights for vector features.

The vector implementation follows the research methodology without changing its
epsilon, dtype, device, stable sorting, or population-variance behavior.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

DEFAULT_SELECTED_RATIO = 0.25
DEFAULT_EPSILON = 1e-12


@dataclass(frozen=True)
class VectorStatistics:
    """Population statistics; beta is zero outside selected_indices."""

    mean: torch.Tensor
    variance: torch.Tensor
    mean_variance: torch.Tensor
    normalized_variance: torch.Tensor
    selected_indices: torch.Tensor
    beta: torch.Tensor
    reference_rows: int
    feature_dimension: int
    selected_count: int
    selected_ratio: float
    epsilon: float


def _require_floating_finite(value: torch.Tensor, name: str) -> None:
    if not isinstance(value, torch.Tensor):
        raise TypeError(f"{name} must be a torch.Tensor")
    if not value.is_floating_point():
        raise TypeError(f"{name} must have a floating dtype")
    if not bool(torch.isfinite(value).all()):
        raise ValueError(f"{name} contains a non-finite value")


def _validate_parameters(selected_ratio: float, epsilon: float) -> None:
    if not math.isfinite(float(selected_ratio)) or not 0.0 < float(selected_ratio) <= 1.0:
        raise ValueError("selected_ratio must be finite and satisfy 0 < ratio <= 1")
    if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")


def _selected_count(dimension: int, selected_ratio: float) -> int:
    count = int(math.floor(int(dimension) * float(selected_ratio)))
    if count < 1:
        raise ValueError(
            "floor(feature_dimension * selected_ratio) is zero; "
            "increase the dimension or selected_ratio"
        )
    return count


def _stable_order(variance: torch.Tensor, *, dim: int) -> torch.Tensor:
    """Equal variances retain ascending original feature index."""
    try:
        return torch.argsort(variance, dim=dim, stable=True)
    except TypeError as error:
        raise RuntimeError(
            "this PyTorch build does not provide stable torch.argsort; "
            "a deterministic tie policy is required"
        ) from error


def log_logistic_weights_from_variance(
    variance: torch.Tensor,
    selected_indices: torch.Tensor,
    *,
    epsilon: float = DEFAULT_EPSILON,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return normalized population variance and dense additive weights."""
    _require_floating_finite(variance, "variance")
    if bool((variance < 0).any()):
        raise ValueError("variance must be nonnegative")
    if not math.isfinite(float(epsilon)) or float(epsilon) <= 0.0:
        raise ValueError("epsilon must be finite and positive")
    if not isinstance(selected_indices, torch.Tensor):
        raise TypeError("selected_indices must be a torch.Tensor")
    if selected_indices.dtype != torch.long or selected_indices.device != variance.device:
        raise ValueError("selected_indices must be torch.long on the variance device")
    if variance.ndim != 1:
        raise ValueError("variance must have shape [D]")
    dimension = int(variance.shape[0])
    if selected_indices.ndim != 1 or selected_indices.numel() < 1:
        raise ValueError("vector selected_indices must have shape [K] with K >= 1")
    if bool((selected_indices < 0).any()) or bool((selected_indices >= dimension).any()):
        raise ValueError("selected vector index is out of range")
    if torch.unique(selected_indices).numel() != selected_indices.numel():
        raise ValueError("selected vector indices must be unique")

    mean_variance = variance.mean()
    normalized = variance / (mean_variance + float(epsilon))
    selected_normalized = normalized.index_select(0, selected_indices)
    selected_beta = 1.0 / (1.0 + selected_normalized)
    beta = torch.zeros_like(variance)
    beta.index_copy_(0, selected_indices, selected_beta)
    if (
        not bool(torch.isfinite(normalized).all())
        or not bool(torch.isfinite(selected_beta).all())
        or bool((selected_beta <= 0).any())
        or bool((selected_beta > 1).any())
    ):
        raise ValueError("Log-Logistic weights must be finite and satisfy 0 < beta <= 1")
    return normalized, beta


def build_vector_statistics(
    normal_memory: torch.Tensor,
    *,
    selected_ratio: float = DEFAULT_SELECTED_RATIO,
    epsilon: float = DEFAULT_EPSILON,
) -> VectorStatistics:
    """Compute population statistics from normal memory [N, D]."""
    _validate_parameters(selected_ratio, epsilon)
    _require_floating_finite(normal_memory, "normal_memory")
    if normal_memory.ndim != 2:
        raise ValueError("normal_memory must have shape [N, D]")
    reference_rows, dimension = map(int, normal_memory.shape)
    if reference_rows < 1 or dimension < 1:
        raise ValueError("normal_memory must be non-empty")

    count = _selected_count(dimension, selected_ratio)
    variance, mean = torch.var_mean(normal_memory, dim=0, unbiased=False)
    selected = _stable_order(variance, dim=0)[:count]
    normalized, beta = log_logistic_weights_from_variance(
        variance, selected, epsilon=epsilon
    )
    return VectorStatistics(
        mean=mean,
        variance=variance,
        mean_variance=variance.mean(),
        normalized_variance=normalized,
        selected_indices=selected,
        beta=beta,
        reference_rows=reference_rows,
        feature_dimension=dimension,
        selected_count=count,
        selected_ratio=float(selected_ratio),
        epsilon=float(epsilon),
    )
