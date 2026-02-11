import dataclasses

import torch


@dataclasses.dataclass
class PredictorConfig:
    image_channels: int = 4
    video_channels: int = 1024
    hidden_size: int = 1024
    vae_resolution: int = 28
    num_heads: int = 16
    num_layers: int = 24
    num_denoise_steps: int = 12
    primary_image_key: str = "image"
    ignore_image_keys: list = dataclasses.field(default_factory=list)

    # VAE config
    vae_repo: str = "stabilityai/sd-vae-ft-mse"

    # VJEPA2 config
    vjepa_repo: str = "facebook/vjepa2-vitl-fpc64-256"
    num_fusion_layers: int = 4  # Number of VAE-VJEPA cross-attention layers

    action_dim: int = 7
    state_dim: int = 8
    max_action_dim: int = 32
    max_state_dim: int = 32
    use_scalar_tokenizer: bool = True
    horizon: int = 15
    max_token_len: int = 100
    horizon_skip: int = 3
    
    # Loss weight for VAE prediction (single-stream architecture)
    vae_loss_weight: float = 1.0

    # Device configuration
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32
