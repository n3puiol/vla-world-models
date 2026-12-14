---
layout: default
title: Getting Started
nav_order: 2
---

# Getting Started

## Prerequisites

- Python 3.12+
- [uv](https://github.com/astral-sh/uv) package manager
- CUDA-compatible GPU (recommended: 24GB+ VRAM for full model)

## Installation

### Clone the Repository

```bash
git clone --recurse-submodules https://github.com/YOUR_USERNAME/HALlucinator.git
cd HALlucinator
```

lerobot 0.7.1 is installed from its git tag by `uv sync` (see the README, "`lerobot` dependency").

### Install Dependencies

Using uv (recommended):

```bash
uv sync
```

This installs all Python dependencies including PyTorch 2.10, lerobot 0.7.1, diffusers, transformers 5.x, Accelerate, and Hydra.

### HPC Cluster Setup (Habrok)

For HPC clusters where uv may have issues:

```bash
module load Miniconda3/22.11.1-1
conda create -n hal python=3.12
conda activate hal
# pip ignores [tool.uv]; install the exact lock (exported with uv elsewhere)
uv export --frozen --no-dev --no-emit-project --no-hashes -o requirements.lock.txt
pip install --no-deps -r requirements.lock.txt
pip install --no-deps -e .
```

## Verify Installation

Run a quick test with a small model:

```bash
uv run scripts/train.py model=small training=fast
```

This runs a minimal training loop (1000 steps) with a small model to verify everything works.

## Dataset Setup

HALlucinator uses LeRobot datasets from HuggingFace. The default configuration includes 30+ robotics datasets that are automatically downloaded on first use.

### Supported Datasets

The default config (`configs/config.yaml`) includes:

- **DROID** (`cadene/droid_1.0.1_v30`) - Large-scale robot manipulation
- **TACO Play** (`lerobot/taco_play`) - Tabletop manipulation
- **VIOLA** (`n3puiol/viola_lerobot`) - Multi-task manipulation
- **Something-Something V2** (`n3puiol/something_something_v2_lerobot`) - Human video
- And 25+ more datasets

### Using a Single Dataset

To train on a specific dataset, create a custom config or override:

```yaml
# configs/single_dataset.yaml
defaults:
  - config
  - _self_

datasets:
  - repo_id: lerobot/taco_play
    sequence_keys:
      - action
      - observation.images.rgb_static
    image_key: observation.images.rgb_static
```

```bash
uv run scripts/train.py --config-name=single_dataset
```

### Multi-View Datasets

For datasets with multiple camera views, specify secondary image keys:

```yaml
datasets:
  - repo_id: cadene/droid_1.0.1_v30
    sequence_keys:
      - action
      - observation.images.exterior_1_left
      - observation.images.wrist_left
    image_key: observation.images.exterior_1_left
    secondary_image_keys:
      - observation.images.wrist_left
```

### LeRobot Dataset Conversion

If you have a LeRobot v2.1 dataset that needs conversion to v3.0:

```bash
# Requires lerobot>=0.4.0
python -m lerobot.datasets.v30.convert_dataset_v21_to_v30 \
  --repo-id=your_dataset_repo_id \
  --branch v2.1 \
  --force-conversion \
  --push-to-hub=false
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

## GPU Memory Requirements

| Model Size | Min VRAM | Recommended |
|------------|----------|-------------|
| Small (6 layers) | 16GB | 24GB |
| Default (24 layers) | 24GB | 40GB+ |

Tips for limited VRAM:
- Use gradient accumulation: `training.gradient_accumulation_steps=4`
- Reduce batch size: `training.batch_size=1`
- Use fp16 instead of bf16: `training.amp_dtype=float16`

## Next Steps

- [Usage](usage) - Training and inference commands
- [Configuration](configuration) - Full config reference
- [Architecture](architecture) - Model design details
