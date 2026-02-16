---
layout: default
title: Home
nav_order: 1
---

# HALlucinator

Video prediction for robotics using VAE-VJEPA2 fusion and flow matching.

---

## Overview

HALlucinator is a machine learning framework for predicting future video frames from historical observations. It combines:

- **Stable Diffusion VAE** for image reconstruction in latent space
- **VJEPA2** (Meta's video encoder) for semantic video understanding
- **Diffusion Transformer (DiT)** with factorized spatial-temporal attention
- **Flow matching** for efficient training and inference

The model is designed for robotics applications, supporting action and proprioceptive state conditioning, with multi-view camera support.

## Features

- Multi-dataset training with 30+ LeRobot datasets
- Multi-view camera support (primary + secondary views)
- Flow matching with adaptive ODE solvers (Euler/Heun)
- Hydra-based configuration management
- Mixed precision training (bf16/fp16) with Accelerate
- Distributed training support
- `torch.compile` for faster training
- Gradient checkpointing for memory efficiency
- Weights & Biases experiment tracking
- Checkpoint save/resume with best model tracking

## Quick Start

```bash
# Clone with submodules
git clone --recurse-submodules https://github.com/YOUR_USERNAME/HALlucinator.git
cd HALlucinator

# Install dependencies
uv sync

# Run training (small model for testing)
uv run scripts/train.py model=small training=fast

# Run full training
uv run scripts/train.py
```

## Documentation

- [Getting Started](getting-started) - Installation and setup
- [Usage](usage) - Training and inference commands
- [Configuration](configuration) - Hydra config reference
- [Architecture](architecture) - Model design and components
