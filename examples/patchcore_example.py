"""Small CPU-only example using precomputed PatchCore neighbor indices."""

import torch

from low_variance_channel_reweighting import build_vector_statistics
from low_variance_channel_reweighting.adapters import patchcore_score


def main() -> None:
    memory = torch.tensor(
        [[0., 0., 0., 0.], [0., 2., 2., 2.], [0., 4., 4., 4.]],
        dtype=torch.float32,
    )
    statistics = build_vector_statistics(memory)
    query = torch.tensor([[1., 1., 1., 1.], [1., 3., 3., 3.]])

    # These indices are supplied by a prior PatchCore k=1 search.
    nn_index = torch.tensor([0, 1], dtype=torch.long)
    reference = memory.index_select(0, nn_index)
    baseline = (query - reference).square().sum(dim=-1)
    proposed = patchcore_score(
        baseline, query, statistics, normal_memory=memory, nn_index=nn_index
    )

    print("Low25% channels:", statistics.selected_indices.tolist())
    print("Log-Logistic beta:", statistics.beta.tolist())
    print("Baseline patch scores:", baseline.tolist())
    print("Proposed patch scores:", proposed.tolist())


if __name__ == "__main__":
    main()
