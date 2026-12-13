import pytest
import torch

from low_variance_channel_reweighting import build_vector_statistics
from low_variance_channel_reweighting.adapters import (
    patchcore_score,
    restore_patchcore_pixel_maps,
)


def _case():
    memory = torch.tensor([[0., 0., 0., 0.], [0., 2., 2., 2.]])
    query = torch.tensor([[1., 1., 1., 1.], [2., 3., 3., 3.]])
    index = torch.tensor([0, 1], dtype=torch.long)
    reference = memory.index_select(0, index)
    baseline = (query - reference).square().sum(-1)
    return memory, query, index, reference, baseline


def test_precomputed_nn_is_preserved_and_both_inputs_agree():
    memory, query, index, reference, baseline = _case()
    stats = build_vector_statistics(memory)
    original_index = index.clone()
    by_index = patchcore_score(
        baseline, query, stats, normal_memory=memory, nn_index=index
    )
    by_reference = patchcore_score(
        baseline, query, stats, matched_reference=reference
    )
    torch.testing.assert_close(by_index, by_reference, rtol=0, atol=0)
    torch.testing.assert_close(by_index, baseline + torch.tensor([1., 4.]))
    assert torch.equal(index, original_index)


def test_rejects_baseline_or_nn_mismatch():
    memory, query, index, _, baseline = _case()
    stats = build_vector_statistics(memory)
    with pytest.raises(ValueError, match="reconstruction failed"):
        patchcore_score(baseline + 1, query, stats, normal_memory=memory, nn_index=index)
    with pytest.raises(ValueError, match="out of normal_memory range"):
        patchcore_score(baseline, query, stats, normal_memory=memory, nn_index=torch.tensor([0, 9]))


def test_native_pixel_map_restoration_is_delegated():
    class Segmentor:
        def __init__(self):
            self.received = None

        def convert_to_segmentation(self, grid):
            self.received = grid
            return [grid[0]]

    segmentor = Segmentor()
    patches = torch.arange(4, dtype=torch.float32)
    maps = restore_patchcore_pixel_maps(
        patches, batch_size=1, patch_shape=(2, 2), native_segmentor=segmentor
    )
    torch.testing.assert_close(segmentor.received, patches.reshape(1, 2, 2))
    torch.testing.assert_close(maps[0], segmentor.received[0])
