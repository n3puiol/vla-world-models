import dataclasses

import torch


@dataclasses.dataclass
class PredictorConfig:
    in_channel: int = 4  # VAE latent dimension (must match VAE output dim)
    hidden_size: int = 1024  # Also used as vjepa_dim (must match VJEPA output dim)
    vae_resolution: int = 28
    num_heads: int = 16
    num_layers: int = 24
    horizon: int = 6
    history_len: int = 6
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
    action_horizon: int = 12
    max_token_len: int = 100

    # Loss weights for dual prediction
    vae_loss_weight: float = 1.0
    vjepa_loss_weight: float = 1.0

    # Device configuration
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32
