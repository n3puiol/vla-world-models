---
layout: default
title: Architecture
nav_order: 5
---

# Architecture

## Overview

HALlucinator predicts future video frames by combining two complementary representations:

1. **VAE latents** - Low-level visual reconstruction features
2. **VJEPA2 features** - High-level semantic video understanding

These are fused using cross-attention and processed by a diffusion transformer to generate future frames.

```
Input Frames → VAE Encoder → Latents ─┬─→ Cross-Attention Fusion → DiffusionTransformer → Future Latents → VAE Decoder → Predicted Frames
                                      │
History Frames → VJEPA2 → Features ───┘
```

## Components

### Predictor

The main model class (`models/predictor.py`) orchestrates all components:

```python
class Predictor(nn.Module):
    def __init__(self, config: PredictorConfig):
        # Frozen pre-trained models
        self._vae = AutoencoderKL.from_pretrained(...)      # Stable Diffusion VAE
        self._vjepa = AutoModel.from_pretrained(...)        # VJEPA2 video encoder

        # Trainable components
        self._vae_proj = nn.Linear(4, hidden_size)          # Project VAE latents
        self._vae_vjepa_cross_attn = nn.ModuleList([...])   # Fusion layers
        self._action_embedder = nn.Sequential(...)          # Action conditioning
        self._state_embedder = nn.Sequential(...)           # State conditioning
        self._diffusion_transformer = DiffusionTransformer(...)
```

### VAE (Frozen)

The Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`) provides:
- **Encoder**: Compresses 224x224 RGB images to 28x28x4 latents
- **Decoder**: Reconstructs images from latents

The VAE is frozen during training - only used for encoding/decoding.

### VJEPA2 (Frozen)

Meta's VJEPA2 (`facebook/vjepa2-vitl-fpc64-256`) extracts semantic video features:
- Processes video clips as input
- Outputs contextualized frame features
- Captures temporal dynamics and semantics

VJEPA2 is also frozen - used only for feature extraction.

### Fusion Module

Cross-attention layers (`models/fusion.py`) combine VAE and VJEPA2 features:

```python
class Fusion(nn.Module):
    # VAE features (queries) attend to VJEPA2 features (keys/values)
    # Enriches low-level VAE latents with semantic VJEPA2 information
```

The fusion process:
1. Project VAE latents to hidden dimension
2. Use VAE features as queries
3. Use VJEPA2 features as keys and values
4. Cross-attention injects semantic context into VAE representation

### Diffusion Transformer

The DiffusionTransformer (`models/dit.py`) generates future frames:

- **Input**: Fused VAE-VJEPA2 features + noise
- **Conditioning**: Timestep, actions, robot state
- **Output**: Denoised VAE latents for future frames

Key features:
- Sinusoidal timestep embeddings
- 2D positional embeddings for spatial structure
- Causal masking for autoregressive generation

## Training Pipeline

1. **Encode history**: VAE encodes past frames to latents
2. **Extract VJEPA2 features**: Process video history through VJEPA2
3. **Fuse features**: Cross-attention combines VAE and VJEPA2 representations
4. **Diffusion training**: Train transformer to denoise future frame latents
5. **Conditioning**: Inject action and state information

## Inference Pipeline

1. Encode history frames with VAE
2. Extract VJEPA2 features from history
3. Fuse features via cross-attention
4. Sample noise for future frames
5. Iteratively denoise using diffusion transformer
6. Decode predicted latents with VAE

## Design Decisions

**Why VAE + VJEPA2?**
- VAE provides precise pixel-level reconstruction
- VJEPA2 provides semantic understanding of video dynamics
- Fusion combines the best of both worlds

**Why Diffusion?**
- Handles multimodal future distributions
- Produces high-quality, diverse predictions
- Well-suited for video generation tasks

**Why Cross-Attention Fusion?**
- Allows selective integration of semantic features
- More flexible than concatenation or addition
- Preserves spatial structure of VAE latents
