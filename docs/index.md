---
layout: default
title: Home
nav_order: 1
---

# HALlucinator

Video prediction for robotics using VAE-VJEPA2 fusion and diffusion transformers.

---

## Overview

HALlucinator is a machine learning framework for predicting future video frames from historical observations. It combines:

- **Stable Diffusion VAE** for image reconstruction in latent space
- **VJEPA2** (Meta's video encoder) for semantic video understanding
- **Cross-attention fusion** to combine VAE and VJEPA2 features
- **Diffusion Transformer** for generating future frames

The model is designed for robotics applications, supporting action and proprioceptive state conditioning.

## Features

- Multi-dataset training with LeRobot integration
- Hydra-based configuration management
- Mixed precision training with AMP
- Weights & Biases experiment tracking
- EMA model averaging
- Checkpoint save/resume

## Quick Start

```bash
# Clone with submodules
git clone --recurse-submodules https://github.com/n3puiol/HALlucinator.git
cd HALlucinator

# Install dependencies
uv sync

# Run training
uv run scripts/train.py
```

## Documentation

- [Getting Started](getting-started) - Installation and setup
- [Usage](usage) - Training and inference commands
- [Configuration](configuration) - Hydra config reference
- [Architecture](architecture) - Model design and components
