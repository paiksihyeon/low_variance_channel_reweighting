import pytest
import torch

from low_variance_channel_reweighting import (
    build_vector_statistics,
    fixed_squared_l2_score,
    weighted_squared_residual,
)


def test_population_variance_low25_and_log_logistic_weights():
    memory = torch.tensor(
        [[0., 0., 0., 0., 0., 0., 0., 0.],
         [0., 2., 2., 4., 6., 8., 10., 12.]], dtype=torch.float64
    )
    stats = build_vector_statistics(memory)
    expected_variance = torch.tensor([0., 1., 1., 4., 9., 16., 25., 36.], dtype=torch.float64)
    torch.testing.assert_close(stats.variance, expected_variance, rtol=0, atol=0)
    assert stats.selected_count == 2  # floor(8 * 0.25)
    assert stats.selected_indices.tolist() == [0, 1]  # stable tie with channel 2
    assert stats.mean_variance == expected_variance.mean()
    expected_beta = 1 / (1 + expected_variance[1] / (expected_variance.mean() + 1e-12))
    torch.testing.assert_close(stats.beta[0], torch.tensor(1., dtype=torch.float64))
    torch.testing.assert_close(stats.beta[1], expected_beta)
    assert torch.count_nonzero(stats.beta[2:]) == 0
    assert stats.beta.dtype == memory.dtype and stats.beta.device == memory.device


def test_selected_squared_residual_is_additive_to_full_baseline():
    memory = torch.tensor([[0., 0., 0., 0.], [0., 2., 4., 6.]])
    stats = build_vector_statistics(memory)
    query = torch.tensor([[1., 2., 3., 4.]])
    reference = memory[:1]
    score = fixed_squared_l2_score(query, reference, stats)
    torch.testing.assert_close(score.base, torch.tensor([30.]))
    torch.testing.assert_close(score.additional, torch.tensor([1.]))
    torch.testing.assert_close(score.final, torch.tensor([31.]))
    torch.testing.assert_close(
        weighted_squared_residual(query, reference, stats), score.additional
    )


def test_floor_zero_is_rejected():
    with pytest.raises(ValueError, match="floor"):
        build_vector_statistics(torch.ones(2, 3))
