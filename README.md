# Low-Variance Channel Reweighting

**Methodology Implementation and PatchCore Integration**

Official implementation of the proposed method in the research paper:

**Low-Variance Channel Reweighting for Unsupervised Detection of Fine-Grained Semiconductor Defects**

---

## Overview

Low-Variance Channel Reweighting is a method for unsupervised anomaly detection that emphasizes feature channels exhibiting low variance across normal reference features.

The method aims to increase the contribution of these channels during anomaly score computation while preserving the original feature representations and nearest-neighbor matching results.

The proposed approach consists of three steps:

1. **Low-Variance Channel Selection:** Identify the 25% of feature channels with the lowest variance in the normal memory bank.
2. **Log-Logistic Weighting:** Assign additional weights to the selected channels based on their normalized variance.
3. **Anomaly Score Reweighting:** Incorporate the weighted channel-wise residuals into the original anomaly score.

This repository provides the core implementation of the proposed methodology and a lightweight integration with **PatchCore**.

---

## Methodology

### 1. Low-Variance Channel Selection

Given a normal memory bank $M \in \mathbb{R}^{N \times D}$, where $N$ is the number of normal reference features and $D$ is the feature dimension, the population variance of each channel $d$ is calculated as:

```math
v_d = \frac{1}{N}\sum_{i=1}^{N}(M_{i,d}-\mu_d)^2
```

where $\mu_d$ denotes the mean value of channel $d$ across the normal memory bank.

The feature channels are sorted in ascending order of variance, and the lowest 25% are selected:

```math
L = \operatorname{LowK}(v), \qquad K = \lfloor 0.25D \rfloor
```

where $L$ represents the set of selected low-variance channels.

### 2. Log-Logistic Weighting

The variance of each channel is normalized using the mean variance across all feature channels:

```math
r_d = \frac{v_d}{\bar{v}+\epsilon}
```

where

```math
\bar{v} = \frac{1}{D}\sum_{d=1}^{D}v_d
```

and $\epsilon$ is a small constant for numerical stability.

The additional weight for each channel is defined using a Log-Logistic function:

```math
\beta_d =
\begin{cases}
\displaystyle \frac{1}{1+r_d}, & d \in L \\
0, & d \notin L
\end{cases}
```

This function assigns larger additional weights to selected channels with lower normalized variance.

Unselected channels receive no additional weighting, but their original contributions to the baseline anomaly score are preserved.

### 3. Anomaly Score Reweighting

Let $q_i \in \mathbb{R}^{D}$ denote a test feature and $m_{n(i)} \in \mathbb{R}^{D}$ denote its normal reference selected by the original nearest-neighbor search.

The squared residual contribution of channel $d$ is:

```math
c_{i,d}=(q_{i,d}-m_{n(i),d})^2
```

The additional anomaly score is calculated as:

```math
S_{\mathrm{add}}(q_i)
=
\sum_{d \in L}\beta_d c_{i,d}
```

The final anomaly score is obtained by combining the original baseline score with the additional contribution:

```math
\boxed{
S_{\mathrm{proposed}}(q_i)
=
S_{\mathrm{baseline}}(q_i)
+
S_{\mathrm{add}}(q_i)
}
```

The proposed method preserves the original nearest-neighbor assignments and introduces no additional reference search.

---

## PatchCore Integration

The repository includes a PatchCore adapter that applies Low-Variance Channel Reweighting to the original PatchCore anomaly scoring process.

### Integration Pipeline

**Step 1 — Normal Memory Bank**

Use the normal memory bank constructed by PatchCore to estimate channel-wise variance and calculate the Log-Logistic weights.

**Step 2 — Nearest-Neighbor Matching**

Retain the nearest-neighbor assignments obtained from the original PatchCore feature matching process.

**Step 3 — Additional Score Computation**

Calculate the weighted squared residuals between each test feature and its matched normal reference using the selected low-variance channels.

**Step 4 — Final Anomaly Score**

Combine the original PatchCore patch score with the additional weighted contribution.

The resulting patch scores can be processed using the original PatchCore segmentation pipeline to generate pixel-level anomaly maps.

### Key Properties

- **Feature Preservation:** No modification to the original feature extractor or extracted feature representations.
- **Memory Bank Preservation:** The existing normal memory bank is retained.
- **Fixed Nearest Neighbors:** No additional nearest-neighbor search or reference reassignment.
- **Score-Level Integration:** The proposed method modifies anomaly score computation without changing the original matching process.
- **Modular Implementation:** The weighting and scoring components can be used independently of the PatchCore adapter.

The adapter is designed to integrate with an existing PatchCore implementation rather than replace the complete PatchCore pipeline.

---

## Repository Structure

```text
low_variance_channel_reweighting/
│
├── README.md
├── pyproject.toml
├── requirements.txt
├── .gitignore
│
├── src/
│   └── low_variance_channel_reweighting/
│       ├── __init__.py
│       ├── weighting.py
│       ├── scoring.py
│       │
│       └── adapters/
│           ├── __init__.py
│           └── patchcore.py
│
├── examples/
│   └── patchcore_example.py
│
└── tests/
    ├── test_weighting.py
    └── test_patchcore.py
```

### Main Components

| Component | Description |
|---|---|
| `weighting.py` | Computes normal-reference channel variance, selects low-variance channels, and calculates Log-Logistic weights. |
| `scoring.py` | Computes weighted channel-wise residuals and additional anomaly score contributions. |
| `adapters/patchcore.py` | Integrates the proposed scoring method with fixed PatchCore nearest-neighbor results. |
| `examples/patchcore_example.py` | Demonstrates the methodology and PatchCore adapter using synthetic features. |
| `tests/` | Contains unit tests for the weighting, scoring, and PatchCore integration components. |

---

## Installation

Clone the repository:

```bash
git clone https://github.com/paiksihyeon/low_variance_channel_reweighting.git
cd low_variance_channel_reweighting
```

Install the package and its dependencies:

```bash
pip install -e .
```

---

## Usage

### PatchCore Example

Run the provided example to demonstrate Low-Variance Channel Reweighting with a PatchCore-style scoring process:

```bash
python examples/patchcore_example.py
```

The example demonstrates:

1. Preparing a normal memory bank and test features.
2. Computing low-variance channel statistics and Log-Logistic weights.
3. Using fixed nearest-neighbor matching results.
4. Computing the original and reweighted anomaly scores.
5. Comparing the baseline and proposed patch scores.

The example uses synthetic features and does not require downloading a dataset or pretrained checkpoint.

### Integration with an Existing PatchCore Model

To integrate the method into an existing PatchCore implementation:

1. Obtain the normal memory bank after its construction.
2. Compute the low-variance channel weights from the normal memory bank.
3. Obtain the test features, nearest-neighbor assignments, and baseline patch scores from PatchCore.
4. Apply the PatchCore adapter to compute the additional score contribution.
5. Pass the resulting patch scores to the original PatchCore anomaly map generation pipeline.

The method uses the existing matched normal references and does not modify the nearest-neighbor search procedure.

---

## Citation

If you use this implementation in your research, please cite the corresponding paper:

**Low-Variance Channel Reweighting for Unsupervised Detection of Fine-Grained Semiconductor Defects**

Publication details and BibTeX citation will be provided upon availability.