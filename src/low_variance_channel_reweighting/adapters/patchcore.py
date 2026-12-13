"""PatchCore score adapter for an already selected k=1 nearest neighbor."""

from __future__ import annotations

import torch

from ..scoring import fixed_squared_l2_score
from ..weighting import VectorStatistics, _require_floating_finite

DEFAULT_RTOL = 1e-5
DEFAULT_ATOL = 1e-6


def _fixed_reference(
    query: torch.Tensor,
    *,
    normal_memory: torch.Tensor | None,
    nn_index: torch.Tensor | None,
    matched_reference: torch.Tensor | None,
) -> torch.Tensor:
    by_index = normal_memory is not None or nn_index is not None
    if by_index == (matched_reference is not None):
        raise ValueError("provide either normal_memory with nn_index or matched_reference")
    if matched_reference is not None:
        return matched_reference
    if normal_memory is None or nn_index is None:
        raise ValueError("normal_memory and nn_index must be supplied together")
    _require_floating_finite(normal_memory, "normal_memory")
    if normal_memory.ndim != 2 or normal_memory.shape[1] != query.shape[-1]:
        raise ValueError("normal_memory must have shape [N, D] matching query")
    if normal_memory.dtype != query.dtype or normal_memory.device != query.device:
        raise ValueError("normal_memory and query must share dtype/device")
    if not isinstance(nn_index, torch.Tensor):
        raise TypeError("nn_index must be a torch.Tensor")
    if nn_index.dtype != torch.long or nn_index.device != query.device:
        raise ValueError("nn_index must be torch.long on the query device")
    if nn_index.shape != query.shape[:-1]:
        raise ValueError("nn_index shape must match query leading dimensions")
    if bool((nn_index < 0).any()) or bool((nn_index >= normal_memory.shape[0]).any()):
        raise ValueError("nn_index is out of normal_memory range")
    return normal_memory.index_select(0, nn_index.reshape(-1)).reshape(query.shape)


def patchcore_score(
    baseline_score: torch.Tensor,
    query: torch.Tensor,
    statistics: VectorStatistics,
    *,
    normal_memory: torch.Tensor | None = None,
    nn_index: torch.Tensor | None = None,
    matched_reference: torch.Tensor | None = None,
    rtol: float = DEFAULT_RTOL,
    atol: float = DEFAULT_ATOL,
) -> torch.Tensor:
    """Add low-variance energy to a native k=1 squared-L2 patch score.

    The caller supplies the native NN result and baseline patch score from the
    same PatchCore scoring pass. This function does not search or change them.
    """
    _require_floating_finite(baseline_score, "PatchCore baseline_score")
    if bool((baseline_score < 0).any()):
        raise ValueError("PatchCore baseline_score must be nonnegative")
    if query.ndim < 2:
        raise ValueError("query must have shape [..., D] with at least one patch axis")
    reference = _fixed_reference(
        query,
        normal_memory=normal_memory,
        nn_index=nn_index,
        matched_reference=matched_reference,
    )
    components = fixed_squared_l2_score(query, reference, statistics)
    if components.base.shape != baseline_score.shape:
        raise ValueError("PatchCore fixed squared-L2 Baseline shape mismatch")
    if components.base.dtype != baseline_score.dtype or components.base.device != baseline_score.device:
        raise ValueError("PatchCore features and baseline must share dtype/device")
    if not torch.allclose(components.base, baseline_score, rtol=float(rtol), atol=float(atol)):
        maximum = float((components.base - baseline_score).abs().max().item())
        raise ValueError(
            "PatchCore fixed squared-L2 Baseline reconstruction failed; "
            f"max_abs_error={maximum}"
        )
    proposed = baseline_score + components.additional
    if not bool(torch.isfinite(proposed).all()) or bool((proposed < 0).any()):
        raise ValueError("PatchCore Proposed score must be finite and nonnegative")
    return proposed


def restore_patchcore_pixel_maps(
    patch_scores: torch.Tensor,
    *,
    batch_size: int,
    patch_shape: tuple[int, int],
    native_segmentor: object,
):
    """Delegate map restoration to the existing PatchCore segmentor.

    The native segmentor owns bilinear resize and Gaussian smoothing. Patch
    scores must be in its original flattened batch/patch order.
    """
    height, width = patch_shape
    if batch_size < 1 or height < 1 or width < 1:
        raise ValueError("batch_size and patch_shape must be positive")
    if patch_scores.numel() != batch_size * height * width:
        raise ValueError("patch_scores count does not match batch and patch_shape")
    return native_segmentor.convert_to_segmentation(
        patch_scores.reshape(batch_size, height, width)
    )
