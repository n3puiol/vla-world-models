---
layout: default
title: Architecture
nav_order: 5
---

# Architecture

## Overview

HALlucinator predicts future video frames using a **single-stream flow matching** approach that combines two complementary representations:

1. **VAE latents** - Low-level visual reconstruction features (Stable Diffusion VAE)
2. **VJEPA2 features** - High-level semantic video understanding (used as conditioning only)

The model uses a Diffusion Transformer (DiT) with factorized spatial-temporal attention to generate future VAE latents, which are then decoded to images.

```
                                    ┌─────────────────────────────────────────┐
                                    │         DiffusionTransformer            │
                                    │  ┌─────────────────────────────────┐    │
Input Frames ──► VAE Encoder ──►    │  │  DiT Blocks (spatial/temporal)  │    │  ──► VAE Decoder ──► Predicted Frames
                    │               │  │  - Context cross-attention      │    │
                    │               │  │  - VJEPA cross-attention        │    │
                    └───────────────┼─►│  - Factorized self-attention    │    │
                                    │  │  - AdaLN modulation             │    │
History Frames ──► VJEPA2 ──────────┼─►│                                 │    │
                                    │  └─────────────────────────────────┘    │
Actions/State ──────────────────────┼─►                                       │
                                    └─────────────────────────────────────────┘
```

## Components

### Predictor

The main model class (`models/predictor.py`) orchestrates all components:

```python
class Predictor(nn.Module):
    def __init__(self, config: PredictorConfig):
        # Frozen encoders
        self._image_encoder = ImageEncoder(config)   # Stable Diffusion VAE
        self._video_encoder = VideoEncoder(config)   # VJEPA2

        # Action and state tokenizers
        self._action_tokenizer = ScalarTokenizer(...)
        self._state_tokenizer = ScalarTokenizer(...)

        # Learned null tokens for missing modalities
        self._null_action = nn.Parameter(...)
        self._null_state = nn.Parameter(...)

        # Single-stream diffusion transformer
        self._diffusion_transformer = DiffusionTransformer(...)
```

### ImageEncoder (VAE - Frozen)

The Stable Diffusion VAE (`stabilityai/sd-vae-ft-mse`) provides:
- **Encoder**: Compresses 224x224 RGB images to 28x28x4 latents (784 spatial tokens)
- **Decoder**: Reconstructs images from latents
- Applies scaling factor for stable training

The VAE is frozen during training - only used for encoding/decoding.

### VideoEncoder (VJEPA2 - Frozen)

Meta's VJEPA2 (`facebook/vjepa2-vitl-fpc64-256`) extracts semantic video features:
- Processes video clips with tubelet size of 2 (temporal compression)
- Outputs 1024-dimensional features per patch
- Features are interpolated to match VAE spatial resolution (28x28)

VJEPA2 is frozen - used only as conditioning context.

### DiffusionTransformer

The DiffusionTransformer (`models/dit.py`) generates future VAE latents using flow matching:

```python
class DiffusionTransformer(nn.Module):
    def __init__(self, ...):
        # Timestep embedding
        self.time_encoder = TimestepEmbedder(hidden_size)

        # Input projections
        self.image_encoder = nn.Linear(image_channels, hidden_size)
        self.vjepa_encoder = nn.Linear(vjepa_channels, hidden_size)

        # History fusion transformers (primary and secondary views are
        # fused jointly, tagged by a learned view embedding)
        self.context_fusion = nn.ModuleList([...])
        self.vjepa_context_fusion = nn.ModuleList([...])  # only with video conditioning

        # DiT blocks with alternating spatial/temporal attention
        self.blocks = nn.ModuleList([DiTBlock(...) for _ in range(n_layers)])

        # Zero-initialized output projection
        self.final_linear = nn.Linear(hidden_size, image_channels)
```

### DiT Block

Each DiT block contains:

1. **Context Cross-Attention**: Attends to image history + state tokens
2. **VJEPA Cross-Attention**: Attends to VJEPA2 features (semantic conditioning)
3. **Factorized Self-Attention**: Either spatial or temporal (alternating)
4. **MLP**: Feed-forward with AdaLN modulation

```python
class DiTBlock(nn.Module):
    def forward(self, x, t_embedding, image_context, vjepa_context, ...):
        # 1. Context cross-attention (to image history + state)
        x = x + context_attn(norm(x), context)

        # 2. VJEPA cross-attention (semantic conditioning)
        x = x + vjepa_cross_attn(norm(x), vjepa_context)

        # 3. Factorized self-attention (spatial OR temporal)
        x = x + self_attn(norm(x), attn_bias=action_bias)  # Causal for temporal

        # 4. MLP with AdaLN modulation
        x = x + mlp(modulate(norm(x), shift, scale))

        return x
```

**Factorized Attention:**
- **Spatial blocks** (even layers): Attend across spatial patches within each frame
- **Temporal blocks** (odd layers): Attend across frames with causal masking and action bias

### Multi-View Support

HALlucinator supports multiple camera views:
- **Primary view**: Used for both VAE encoding and VJEPA2 feature extraction
- **Secondary views**: Additional camera angles (e.g., wrist camera), encoded with VAE only
- Secondary features are concatenated to image context for cross-attention

## Flow Matching Training

Unlike traditional diffusion, HALlucinator uses **flow matching** (rectified flow):

```python
def forward(self, observation, actions, state, ...):
    # Encode observations
    image_features = self._image_encoder(images)
    video_features = self._video_encoder(images[:, :history_len])

    # Flow matching training
    noise = torch.randn_like(image_future)
    t = torch.rand(batch_size) * 0.96 + 0.02  # Avoid boundary instability

    # Linear interpolation between noise and target
    x_t = (1 - t) * noise + t * image_future
    target_velocity = image_future - noise

    # Predict velocity
    v_pred = self._diffusion_transformer(x_t, ...)

    return {"loss": F.mse_loss(v_pred, target_velocity)}
```

## Inference Pipeline

Flow matching inference with adaptive solver selection:

```python
def predict_future(self, observation, ...):
    # Initialize with noise
    x_t = torch.randn(batch_size, horizon, num_patches, channels)

    # Choose solver based on step count
    if num_steps >= 10:
        # Heun's method (2nd order) for better quality
        for t in timesteps:
            k1 = model(x_t, t)
            x_pred = x_t + k1 * step_size
            k2 = model(x_pred, t + step_size)
            x_t = x_t + (k1 + k2) * (step_size / 2)
    else:
        # Euler method for fast inference
        for t in timesteps:
            v_pred = model(x_t, t)
            x_t = x_t + v_pred * step_size

    return vae_decoder(x_t)  # Decode to images
```

## Design Decisions

**Why VAE + VJEPA2?**
- VAE provides precise pixel-level reconstruction capability
- VJEPA2 provides semantic understanding of video dynamics
- Cross-attention fusion allows selective integration

**Why Flow Matching?**
- Simpler training objective (velocity prediction vs noise prediction)
- Faster inference with fewer steps
- More stable training dynamics

**Why Factorized Attention?**
- Reduces memory from O((T*N)²) to O(T*N² + N*T²)
- Enables longer sequences and higher resolution
- Temporal causality enforced only where needed

**Why Multi-View Support?**
- Robotics tasks often have multiple cameras (e.g., third-person + wrist)
- Additional views provide complementary information
- Flexible architecture handles varying numbers of views

## Performance Optimizations

- **Gradient checkpointing**: Reduces memory usage during training
- **torch.compile**: JIT compilation for faster forward/backward passes
- **channels_last memory format**: Optimized for conv operations in VAE
- **Flash Attention**: Efficient attention via `scaled_dot_product_attention`
- **Mixed precision (bf16/fp16)**: Faster computation with Accelerate