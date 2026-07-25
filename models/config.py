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
    secondary_image_keys: list = dataclasses.field(default_factory=list)

    # Encoder type: "vae", "cnn", "smolvla", "xvla", or "pi05"
    encoder_type: str = "vae"
    vlm_model_name: str = "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"
    xvla_model_name: str = "lerobot/xvla-libero"
    pi05_model_name: str = "lerobot/pi05_libero_finetuned"

    # CNN encoder config (trainable conv autoencoder; latent channels = image_channels)
    cnn_base_channels: int = 32
    recon_loss_weight: float = 1.0

    # VAE config
    vae_repo: str = "stabilityai/sd-vae-ft-mse"

    # Video encoder config
    use_video_conditioning: bool = True  # False = VAE-only, no video encoder loaded
    video_encoder_type: str = "vjepa2"  # "vjepa2" or "dinov3"
    vjepa_repo: str = "facebook/vjepa2-vitl-fpc64-256"
    dino_repo: str = "facebook/dinov3-vits16-pretrain-lvd1689m"
    num_fusion_layers: int = 4  # Number of VAE-VJEPA cross-attention layers

    max_action_dim: int = 32
    max_state_dim: int = 32
    horizon: int = 15
    max_token_len: int = 100
    horizon_skip: int = 3

    # Device configuration
    device: str = "cpu"  # Device placement handled by Accelerate (or caller)
    dtype: torch.dtype = torch.float32
