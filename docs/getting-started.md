---
layout: default
title: Getting Started
nav_order: 2
---

# Getting Started

## Prerequisites

- Python 3.11+
- [uv](https://github.com/astral-sh/uv) package manager
- CUDA-compatible GPU (recommended)

## Installation

### Clone the Repository

```bash
git clone --recurse-submodules https://github.com/YOUR_USERNAME/HALlucinator.git
cd HALlucinator
```

The `--recurse-submodules` flag is important to fetch the LeRobot and VJEPA2 dependencies.

### Install Dependencies

Using uv (recommended):

```bash
uv sync
```

This installs all Python dependencies including PyTorch, diffusers, transformers, and Hydra.

### HPC Cluster Setup (Habrok)

For HPC clusters where uv may have issues:

```bash
module load Miniconda3/22.11.1-1
conda create -n halucinator python=3.11
conda activate halucinator
pip install -e .
```

## Verify Installation

Run a quick test:

```bash
uv run scripts/train.py training=fast model=small
```

This runs a minimal training loop with a small model to verify everything works.

## Dataset Setup

The default dataset is VIOLA. To use other LeRobot datasets:

### LeRobot v3.0 Format

```bash
python scripts/compute_norm_stats.py \
  --repo-id=your_dataset_repo_id \
  --output-dir=path/to/save/stats
```

### LeRobot v2.1 Format (Legacy)

First download and convert:

```bash
# Download (requires lerobot==0.3.3)
python ./scripts/download_dataset.py --repo-id=your_dataset_repo_id --revision=v2.1

# Convert to v3.0 (requires lerobot>=0.4.0)
python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
  --repo-id=your_dataset_repo_id \
  --branch v2.1 \
  --force-conversion \
  --push-to-hub=false

# Compute normalization stats
python scripts/compute_norm_stats.py --repo-id=your_dataset_repo_id --output-dir=path/to/save/stats
```

## Weights & Biases Setup

HALlucinator uses WandB for experiment tracking. Set up your account:

```bash
wandb login
```

To disable WandB logging:

```bash
uv run scripts/train.py training.wandb_enabled=false
```
