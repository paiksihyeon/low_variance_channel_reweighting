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
├── requirements.minimal.txt
├── environment.yml
├── .gitignore
├── configs/
│   ├── datasets.example.json
│   └── splits/
├── scripts/
│   ├── run_evaluation.py
│   └── evaluate_patchcore.py
│
├── src/
│   └── low_variance_channel_reweighting/
│       ├── __init__.py
│       ├── weighting.py
│       ├── scoring.py
│       ├── evaluation/
│       │   └── exact_pixel_metrics.py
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
    ├── test_patchcore.py
    └── test_evaluation_runner.py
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

## Standalone semiconductor evaluation

The public runner evaluates PatchCore Baseline and this repository's Proposed
adapter on **MIIC_AD → GTanoIC_AD → Real-IAD**, in that order. Each dataset
uses the original study's committed seed-0 normal 80:20 split and runs once.
The split manifests contain relative image paths; dataset images and masks are
not included. The runner never imports the private research project.

PatchCore uses the original `wideresnet50` ImageNet backbone, layers 2 and 3,
256 × 256 input, CPU approximate greedy coreset sampling at fraction `0.00002`,
and exact FAISS `IndexFlatL2` with one neighbor. FAISS `IndexFlatL2` supplies
**squared L2** patch scores. The public adapter keeps that score and its NN
index, then adds the weighted squared residual over the selected channels.
Both methods use the same extracted features, memory bank, search result, and
native PatchCore pixel map restoration (bilinear resize and Gaussian smoothing).

The five reported metrics are Pixel AP, F1, Precision, Recall, and FNR. F1,
Precision, Recall, and FNR use the original test-set F1 maximizing threshold,
selected separately for Baseline and Proposed; tied thresholds use the lowest
threshold. FNR is `FN / (FN + TP)`. Masks are decoded in grayscale, resized by
nearest-neighbor interpolation when needed, and binarized at nonzero.

### Environment

The recorded `patchcore_gpu` environment uses Linux, Python 3.9.25, PyTorch
2.5.1+cu121, torchvision 0.20.1+cu121, and faiss-gpu 1.7.2. `requirements.txt`
records the full Python package list. `environment.yml` records Conda and pip
packages. `requirements.minimal.txt` lists the packages used by this runner;
the full snapshot is preferred for reproducing the study environment. NVIDIA
driver compatibility and compatible wheels are required on the target host.

On a fresh host:
```bash
conda env create -f environment.yml
conda activate patchcore_gpu
python -m pip install --no-deps --no-build-isolation --target .local/patchcore "git+https://github.com/amazon-research/patchcore-inspection.git@fcaa92f124fb1ad74a7acf56726decd4b27cbcad"
python scripts/evaluate_patchcore.py --check-installation
```

On the current server, where `patchcore_gpu` already exists, activate it and
run the isolated PatchCore install and import check without recreating the
environment. The launcher imports this repository's method directly from
`src/`, so an editable package install is not required. The `.local/` target is
ignored by Git and does not change PyTorch, CUDA, FAISS, or the shared Conda
environment. If a checkout of the same official Git repository already exists,
its clean commit can be extracted without cloning its full history:

```bash
mkdir -p .local/patchcore
git -C /path/to/patchcore-checkout archive fcaa92f124fb1ad74a7acf56726decd4b27cbcad src/patchcore | tar -x -C .local/patchcore
python scripts/evaluate_patchcore.py --check-installation
```

This extracts only committed files and excludes local edits. The preflight
compares the extracted package against the pinned commit's file SHA-256, so a
source snapshot can be used even without pip distribution metadata.

The PatchCore source is pinned to the clean public commit above. It is installed
separately because its legacy dependency file does not describe the recorded
CUDA environment. The evaluation verifies the imported module and installed
Git commit or exact clean package file hash before starting. An unrelated
importable source tree does not pass this check.

### Dataset paths and GPU

Copy `configs/datasets.example.json` to `configs/datasets.local.json` and edit
the three paths to point to local dataset roots. The local file is ignored by
Git. Each root must contain the relative paths in its matching split manifest
under `configs/splits/`. The runner only reads the datasets.

Check GPU occupancy before starting:

```bash
nvidia-smi
nvidia-smi -i 1
```

`--gpu` selects a **physical** GPU; the default is `1`. The launcher sets
`CUDA_VISIBLE_DEVICES` before starting each child process, so the child uses
`cuda:0` internally. Change the physical index with the option alone. All
datasets run in one process at a time, and the next dataset starts only after
both methods for the current one have finished and its result has been saved.

```bash
# Validate split paths without loading a model or initializing CUDA.
python scripts/run_evaluation.py --dataset all --seed 0 --check-only

# Default physical GPU 1; all datasets in the stated order.
python scripts/run_evaluation.py --gpu 1 --dataset all --seed 0

# Physical GPU 0, with the same internal cuda:0 mapping.
python scripts/run_evaluation.py --gpu 0 --dataset all --seed 0

# One dataset; --data-root can replace the local config for this case.
python scripts/run_evaluation.py --gpu 1 --dataset MIIC_AD --seed 0
python scripts/run_evaluation.py --gpu 1 --dataset GTanoIC_AD --seed 0
python scripts/run_evaluation.py --gpu 1 --dataset Real-IAD --seed 0
```

Each completed dataset writes `results/<dataset>/metrics.csv`, `result.json`,
and `config.json` immediately. Its run log and any failure JSON are saved in
the same dataset folder. `results/summary.csv` contains the measured Baseline
and Proposed rows from all completed datasets and is updated after each
successful dataset. The launcher stops on failure; earlier results remain in
place. Existing result files are never overwritten. The top-level `results/`
directory is created automatically and ignored by Git.

## Citation

If you use this implementation in your research, please cite the corresponding paper:

**Low-Variance Channel Reweighting for Unsupervised Detection of Fine-Grained Semiconductor Defects**

Publication details and BibTeX citation will be provided upon availability.
