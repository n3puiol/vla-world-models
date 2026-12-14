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
├── config.yaml          # Main config (multi-dataset pretraining)
├── libero.yaml          # LIBERO finetuning config
├── pretrain.yaml        # Alternative pretraining config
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
| `hidden_size` | 1024 | Transformer hidden dimension (must match VJEPA2 output) |
| `num_heads` | 16 | Number of attention heads |
| `num_layers` | 24 | Number of DiT blocks |
| `num_denoise_steps` | 12 | Flow matching inference steps |
| `image_channels` | 4 | VAE latent channels |
| `video_channels` | 1024 | VJEPA2 feature dimension |
| `vae_resolution` | 28 | VAE latent spatial size |
| `vae_repo` | `stabilityai/sd-vae-ft-mse` | HuggingFace VAE model |
| `vjepa_repo` | `facebook/vjepa2-vitl-fpc64-256` | HuggingFace VJEPA2 model |
| `max_action_dim` | 32 | Max action dim (for variable-dim datasets) |
| `max_state_dim` | 32 | Max state dim (for variable-dim datasets) |
| `encoder_type` | `vae` | `vae`, `cnn` (trainable autoencoder, used for PushT), `smolvla`, `xvla`, `pi05` |
| `use_video_conditioning` | true | V-JEPA 2 / DINOv3 conditioning; PushT configs set false |
| `dim_aware_tokens` | false | Dimension embedding before the tokenizer nonlinearity (review 1.1; on in v2 configs) |
| `causal_action_conditioning` | false | Frame k conditioned on actions 0..k only (review 1.6; on in `pusht_v2`) |
| `cnn_stats_mode` | `freeze` | CNN latent stats: `freeze` after 2000 updates, or `ema` for the whole run (review 1.13) |

### Model Presets

**default** - Full model for production training:
```yaml
hidden_size: 1024
num_heads: 16
num_layers: 24
num_denoise_steps: 12
```

**small** - Reduced model for testing:
```yaml
hidden_size: 512
num_heads: 4
num_layers: 6
```

## Training Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `batch_size` | 4 | Training batch size per GPU |
| `learning_rate` | 1e-5 | Initial learning rate |
| `num_train_steps` | 200000 | Total training steps |
| `warmup_steps` | 5000 | LR warmup steps |
| `weight_decay` | 1e-4 | AdamW weight decay |
| `gradient_clip` | 1.0 | Gradient clipping norm |
| `use_amp` | true | Mixed precision training |
| `amp_dtype` | bfloat16 | AMP dtype (`bfloat16` or `float16`) |
| `gradient_accumulation_steps` | 1 | Gradient accumulation for larger effective batch |
| `use_compile` | true | Use `torch.compile()` for faster training |

### EMA Configuration

| Parameter | Default | Description |
|-----------|---------|-------------|
| `ema_decay` | null | EMA decay rate. Null in `training/default.yaml`; every PushT training config sets `0.999`. Evaluation loads EMA weights when a checkpoint has them (`models/checkpoint.py`) |

### Logging & Checkpoints

| Parameter | Default | Description |
|-----------|---------|-------------|
| `log_interval` | 100 | Steps between log outputs |
| `save_interval` | 5000 | Steps between checkpoints |
| `eval_interval` | 1000 | Steps between prediction visualization |
| `checkpoint_dir` | `checkpoints` | Checkpoint save directory |
| `wandb_enabled` | true | Enable WandB logging |
| `log_sanity_check_images` | false | Log input images at step 0 |
| `seed` | 0 | Seeds torch, numpy, random and the dataloader (null = unseeded) |
| `val_fraction` | 0.0 | Held-out episode fraction per dataset; > 0 enables the fixed-noise validation loss used for best-checkpoint selection |
| `split_seed` | 0 | Seed of the episode split (stored in the checkpoint as `data_split`) |
| `val_batches` | 20 | Validation batches per evaluation |
| `keep_best_only` | false | Delete the previous best checkpoint when a new best is saved |
| `augment` | true | Random image augmentation (training only; evaluation never augments) |
| `mask_padded_future` | false | Mask the flow loss on padded (out-of-episode) future frames |
| `find_unused_parameters` | true | DDP flag; must stay true for multi-GPU runs (null action/state tokens are unused when both are given) |
| `grad_checkpointing` | true | DiT activation checkpointing during training |

### Optimizer Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `optimizer_type` | adamw | Optimizer type |
| `adam_beta1` | 0.9 | Adam beta1 |
| `adam_beta2` | 0.999 | Adam beta2 |
| `adam_eps` | 1e-8 | Adam epsilon |
| `lr_schedule` | cosine | LR schedule (`cosine` or `constant`) |
| `min_lr` | 1e-6 | Minimum learning rate |

### Resume & Finetuning

| Parameter | Default | Description |
|-----------|---------|-------------|
| `resume` | false | Resume from checkpoint |
| `resume_checkpoint` | null | Path to checkpoint file |
| `reset_step` | false | Reset step counter when resuming (for finetuning) |

### DataLoader Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `num_workers` | 4 | DataLoader workers |
| `shuffle` | true | Shuffle training data |
| `pin_memory` | true | Pin memory for GPU |
| `drop_last` | true | Drop incomplete batches |

## Dataset Configuration

Datasets are configured as a list in the main config file:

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

  - repo_id: lerobot/taco_play
    sequence_keys:
      - action
      - observation.images.rgb_static
      - observation.images.rgb_gripper
    image_key: observation.images.rgb_static
    secondary_image_keys:
      - observation.images.rgb_gripper
```

| Parameter | Description |
|-----------|-------------|
| `repo_id` | HuggingFace dataset repository |
| `sequence_keys` | Keys to load from dataset |
| `image_key` | Primary image observation key |
| `secondary_image_keys` | Additional camera view keys (optional) |
| `action_key` | Action key (default: `action`) |
| `state_key` | State key (default: `observation.state`) |

### Horizon Settings

| Parameter | Default | Description |
|-----------|---------|-------------|
| `horizon` | 15 | Total sequence length (history + future) |
| `horizon_skip` | 3 | Frame skip factor |
| `history_offsets` | null | History frame offsets; null = `range(-horizon, 0, skip)` |
| `future_offsets` | null | Predicted frame offsets; null = `range(0, horizon, skip)` |
| `action_offsets` | null | Action offsets; null = `range(0, horizon, skip)` |

A top-level (or per-dataset) `norm_override: {action: {min, max}, state: {min, max}}` replaces the dataset's normalization bounds; the stats actually used are stored in each checkpoint (`norm_stats`).

The effective history and future lengths are `horizon / horizon_skip` each (e.g., 15/3 = 5 frames each). With the legacy (null) offsets the history is t-15..t-3 and the first predicted frame is the current frame t; `configs/pusht_v2.yaml` uses history t-12..t and predicted frames t+3..t+15.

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

# Custom experiment name
uv run scripts/train.py description=_my_experiment

# Disable torch.compile (for debugging)
uv run scripts/train.py training.use_compile=false

# Use gradient accumulation for larger effective batch
uv run scripts/train.py training.batch_size=2 training.gradient_accumulation_steps=4
```

## Distributed Training

HALlucinator uses [Accelerate](https://huggingface.co/docs/accelerate) for distributed training:

```bash
# Single GPU (default)
uv run scripts/train.py

# Multi-GPU with accelerate
accelerate launch scripts/train.py

# Configure accelerate first
accelerate config
```