---
layout: default
title: Configuration
nav_order: 4
---

# Configuration Reference

HALlucinator uses [Hydra](https://hydra.cc/) for configuration management. Config files are in `configs/`.

## Config Structure

```
configs/
├── config.yaml          # Main config (defaults)
├── pretrain.yaml        # Multi-dataset pretraining
├── model/
│   ├── default.yaml     # Full model (1024 hidden, 24 layers)
│   └── small.yaml       # Small model (for testing)
└── training/
    ├── default.yaml     # Standard training (200k steps)
    ├── fast.yaml        # Quick test (1k steps)
    └── finetune.yaml    # Finetuning settings
```

## Model Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `in_channel` | 4 | VAE latent channels |
| `hidden_size` | 1024 | Transformer hidden dimension (must match VJEPA2) |
| `num_heads` | 16 | Number of attention heads |
| `num_layers` | 24 | Number of transformer layers |
| `num_denoise_steps` | 12 | Diffusion denoising steps |
| `vae_repo` | `stabilityai/sd-vae-ft-mse` | HuggingFace VAE model |
| `vjepa_repo` | `facebook/vjepa2-vitl-fpc64-256` | HuggingFace VJEPA2 model |

### Model Presets

**default** - Full model for production training:
```yaml
hidden_size: 1024
num_heads: 16
num_layers: 24
```

**small** - Reduced model for testing:
```yaml
hidden_size: 1024
num_heads: 4
num_layers: 6
```

## Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` | 1 | Training batch size |
| `learning_rate` | 1e-5 | Initial learning rate |
| `num_train_steps` | 200000 | Total training steps |
| `warmup_steps` | 5000 | LR warmup steps |
| `weight_decay` | 1e-4 | AdamW weight decay |
| `gradient_clip` | 1.0 | Gradient clipping norm |
| `use_amp` | true | Mixed precision training |
| `ema_decay` | 0.999 | EMA model decay rate |

### Logging & Checkpoints

| Parameter | Default | Description |
|-----------|---------|-------------|
| `log_interval` | 100 | Steps between log outputs |
| `save_interval` | 5000 | Steps between checkpoints |
| `eval_interval` | 1000 | Steps between evaluations |
| `checkpoint_dir` | `checkpoints` | Checkpoint save directory |
| `wandb_enabled` | true | Enable WandB logging |

### Optimizer Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `optimizer_type` | adamw | Optimizer type |
| `adam_beta1` | 0.9 | Adam beta1 |
| `adam_beta2` | 0.999 | Adam beta2 |
| `lr_schedule` | cosine | LR schedule type |
| `min_lr` | 1e-6 | Minimum learning rate |

### DataLoader Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_workers` | 4 | DataLoader workers |
| `shuffle` | true | Shuffle training data |
| `pin_memory` | true | Pin memory for GPU |
| `drop_last` | true | Drop incomplete batches |

## Dataset Configuration

Datasets are configured in the main config file:

```yaml
datasets:
  - repo_id: IPEC-COMMUNITY/viola_lerobot
    sequence_keys:
      - action
      - observation.images.agentview_rgb
    image_key: observation.images.agentview_rgb
```

| Parameter | Description |
|-----------|-------------|
| `repo_id` | HuggingFace dataset repository |
| `sequence_keys` | Keys to load from dataset |
| `image_key` | Primary image observation key |

### Horizon Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `history_len` | 5 | Number of past frames |
| `future_len` | 5 | Number of future frames to predict |

## Usage Examples

```bash
# Override single parameter
uv run scripts/train.py training.batch_size=8

# Override multiple parameters
uv run scripts/train.py training.batch_size=8 training.learning_rate=5e-6

# Use preset configs
uv run scripts/train.py model=small training=fast

# Combine presets with overrides
uv run scripts/train.py model=small training.num_train_steps=10000
```
