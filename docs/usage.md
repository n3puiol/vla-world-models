---
layout: default
title: Usage
nav_order: 3
---

# Usage

## Training

### Basic Training

Run with default configuration (VIOLA dataset, default model):

```bash
uv run scripts/train.py
```

### Multi-Dataset Training

Train on multiple robotics datasets:

```bash
uv run scripts/train.py --config-name=multi_dataset
```

### Using Config Presets

Override model and training configurations:

```bash
# Small model with fast training (for testing)
uv run scripts/train.py model=small training=fast

# Multi-dataset with small model
uv run scripts/train.py --config-name=multi_dataset model=small
```

### Parameter Overrides

Override individual parameters:

```bash
uv run scripts/train.py training.batch_size=16 model.hidden_size=512
```

### Finetuning

Resume from a checkpoint:

```bash
uv run scripts/train.py training.resume_checkpoint="path/to/checkpoint.pt"
```

Or use a finetuning config:

```bash
uv run scripts/train.py --config-name=libero training.resume_checkpoint="path/to/checkpoint.pt"
```

## Config Override Examples

Common parameter combinations:

```bash
# Increase batch size and reduce learning rate
uv run scripts/train.py training.batch_size=8 training.learning_rate=5e-6

# Shorter training run
uv run scripts/train.py training.num_train_steps=50000

# Disable mixed precision
uv run scripts/train.py training.use_amp=false

# Custom experiment name
uv run scripts/train.py description=_my_experiment
```

## Monitoring

### Weights & Biases

Training automatically logs to WandB. Access your dashboard at [wandb.ai](https://wandb.ai).

Logged metrics include:
- Training loss
- Learning rate schedule
- Gradient norms
- Validation metrics

### Checkpoints

Checkpoints are saved to `checkpoints/` by default at intervals defined by `training.save_interval`.

## HPC Usage

For Habrok or similar clusters:

```bash
# Activate conda environment
conda activate halucinator

# Run without uv
python scripts/train.py --config-name=multi_dataset model=small description=_my_experiment
```
