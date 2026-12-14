---
layout: default
title: Usage
nav_order: 3
---

# Usage

## Training

### Basic Training

Run with default configuration (multi-dataset pretraining):

```bash
uv run scripts/train.py
```

This trains on 30+ robotics datasets including DROID, TACO Play, VIOLA, and others.

### Using Config Presets

Override model and training configurations:

```bash
# Small model with fast training (for testing)
uv run scripts/train.py model=small training=fast

# Full model with fast training
uv run scripts/train.py training=fast
```

### Parameter Overrides

Override individual parameters:

```bash
# Increase batch size
uv run scripts/train.py training.batch_size=8

# Multiple overrides
uv run scripts/train.py training.batch_size=8 training.learning_rate=5e-6

# Custom experiment name
uv run scripts/train.py description=_my_experiment
```

### Gradient Accumulation

For larger effective batch sizes on limited VRAM:

```bash
# Effective batch size = 2 * 4 = 8
uv run scripts/train.py training.batch_size=2 training.gradient_accumulation_steps=4
```

## Finetuning

### Resume Training

Resume from a checkpoint:

```bash
uv run scripts/train.py training.resume=true training.resume_checkpoint="checkpoints/exp_name/checkpoint_10000.pt"
```

### Finetune on New Dataset

Use `reset_step=true` to start step counter from 0 while loading pretrained weights:

```bash
uv run scripts/train.py \
  --config-name=libero \
  training.resume=true \
  training.resume_checkpoint="checkpoints/pretrained/checkpoint_latest.pt" \
  training.reset_step=true
```

### Finetune Config

Use the finetune training preset for adjusted hyperparameters:

```bash
uv run scripts/train.py \
  training=finetune \
  training.resume=true \
  training.resume_checkpoint="path/to/checkpoint.pt"
```

## Distributed Training

HALlucinator uses [Accelerate](https://huggingface.co/docs/accelerate) for distributed training.

### Multi-GPU Training

```bash
# Configure accelerate (one-time setup)
accelerate config

# Launch training
accelerate launch scripts/train.py
```

### SLURM Cluster

```bash
# Example SLURM script
#SBATCH --nodes=1
#SBATCH --gpus-per-node=4

srun accelerate launch scripts/train.py
```

## Debugging

### Disable Compilation

`torch.compile` can make debugging difficult. Disable it:

```bash
uv run scripts/train.py training.use_compile=false
```

### Disable Mixed Precision

For debugging numerical issues:

```bash
uv run scripts/train.py training.use_amp=false
```

### Quick Validation

Run a minimal training loop to verify setup:

```bash
uv run scripts/train.py model=small training=fast training.num_train_steps=100
```

## Monitoring

### Weights & Biases

Training automatically logs to WandB. Access your dashboard at [wandb.ai](https://wandb.ai).

Logged metrics include:
- Training loss
- Learning rate schedule
- Gradient norms
- Parameter norms
- Predicted future images (every `eval_interval` steps)

To disable WandB:

```bash
uv run scripts/train.py training.wandb_enabled=false
```

### Checkpoints

Checkpoints are saved to `checkpoints/{exp_name}/` at intervals defined by `training.save_interval`.

Files:
- `checkpoint_{step}.pt` - Periodic checkpoints
- `checkpoint_latest.pt` - Symlink to most recent checkpoint

Checkpoint contents:
- Model state dict
- Optimizer state dict
- Scheduler state dict
- Training step and epoch
- Best loss tracking
- EMA weights (if enabled)

## HPC Usage (Habrok)

For HPC clusters where uv may have issues:

```bash
# Load modules
module load Miniconda3/22.11.1-1

# Create conda environment
conda create -n hal python=3.12
conda activate hal
pip install --no-deps -r requirements.lock.txt  # from `uv export`, see the README
pip install --no-deps -e .

# Run training
python scripts/train.py model=small description=_my_experiment
```

## Common Workflows

### Pretraining then Finetuning

```bash
# 1. Pretrain on multiple datasets
uv run scripts/train.py training.num_train_steps=100000

# 2. Finetune on specific dataset
uv run scripts/train.py \
  --config-name=libero \
  training.resume=true \
  training.resume_checkpoint="checkpoints/pretrained/checkpoint_latest.pt" \
  training.reset_step=true \
  training.num_train_steps=50000
```

### Hyperparameter Search

```bash
# Hydra multirun for sweeps
uv run scripts/train.py -m \
  training.learning_rate=1e-5,5e-6,1e-6 \
  training.batch_size=2,4,8
```