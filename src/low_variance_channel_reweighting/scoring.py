"""Additive squared residual for an already fixed query/reference pair."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from .weighting import VectorStatistics, _require_floating_finite


@dataclass(frozen=True)
class SquaredResidualScore:
    base: torch.Tensor
    additional: torch.Tensor
    final: torch.Tensor


def _validate_pair(
    query: torch.Tensor,
    reference: torch.Tensor,
    *,
    dimension: int,
    name: str,
) -> None:
    _require_floating_finite(query, f"{name} query")
    _require_floating_finite(reference, f"{name} reference")
    if query.shape != reference.shape:
        raise ValueError(f"{name} query and reference shapes differ")
    if query.ndim < 1 or int(query.shape[-1]) != int(dimension):
        raise ValueError(f"{name} final feature dimension differs from statistics")
    if query.dtype != reference.dtype or query.device != reference.device:
        raise ValueError(f"{name} query and reference dtype/device differ")


def weighted_squared_residual(
    query: torch.Tensor,
    matched_reference: torch.Tensor,
    statistics: VectorStatistics,
) -> torch.Tensor:
    """Sum beta_d * (query_d - fixed_reference_d)^2 over selected channels."""
    if not isinstance(statistics, VectorStatistics):
        raise TypeError("statistics must be VectorStatistics")
    _validate_pair(
        query,
        matched_reference,
        dimension=statistics.feature_dimension,
        name="vector",
    )
    if (
        statistics.selected_indices.device != query.device
        or statistics.beta.device != query.device
        or statistics.beta.dtype != query.dtype
    ):
        raise ValueError("vector statistics and pair must share dtype/device")
    selected = statistics.selected_indices
    selected_beta = statistics.beta.index_select(0, selected)
    residual = query.index_select(-1, selected) - matched_reference.index_select(
        -1, selected
    )
    additional = (residual.square() * selected_beta).sum(dim=-1)
    if not bool(torch.isfinite(additional).all()) or bool((additional < 0).any()):
        raise ValueError("weighted squared residual is invalid")
    return additional


def fixed_squared_l2_score(
    query: torch.Tensor,
    matched_reference: torch.Tensor,
    statistics: VectorStatistics,
) -> SquaredResidualScore:
    """Return full-dimensional squared L2, additive term, and their sum."""
    additional = weighted_squared_residual(query, matched_reference, statistics)
    base = (query - matched_reference).square().sum(dim=-1)
    final = base + additional
    if not bool(torch.isfinite(base).all()) or not bool(torch.isfinite(final).all()):
        raise ValueError("squared-L2 score is non-finite")
    return SquaredResidualScore(base=base, additional=additional, final=final)
