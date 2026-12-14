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

    # Flags added after the repository review (review/REPO_REVIEW.md). Every
    # default reproduces the legacy behaviour so that checkpoints whose saved
    # config lacks these keys load and compute exactly as before. The v2
    # training configs (configs/pusht_v2.yaml) turn them on.

    # 1.1: dimension embedding enters before the nonlinearity, MLP(x_i * w + E_i),
    # so action/state tokens are no longer permutation invariant across dims
    dim_aware_tokens: bool = False
    # 1.6: frame k is conditioned on actions 0..k only (causal running mean)
    # instead of the mean over the whole action sequence
    causal_action_conditioning: bool = False
    # 1.6: frame/action offsets in env steps. None = legacy layout derived from
    # horizon/horizon_skip: history range(-horizon, 0, skip), future and
    # actions range(0, horizon, skip). New layout: history (-12, ..., 0),
    # future (3, ..., 15), actions (0, ..., 12).
    history_offsets: list | None = None
    future_offsets: list | None = None
    action_offsets: list | None = None
    # 1.13: CNN latent stats: "freeze" (legacy, frozen after 2000 updates) or
    # "ema" (keep updating with the running EMA for the whole run)
    cnn_stats_mode: str = "freeze"

    # Device configuration
    device: str = "cpu"  # Device placement handled by Accelerate (or caller)
    dtype: torch.dtype = torch.float32


def _num_frames(config: PredictorConfig) -> int:
    return config.horizon // config.horizon_skip


def history_offsets(config: PredictorConfig) -> list[int]:
    """Env-step offsets of the history frames (relative to the decision time t)."""
    if config.history_offsets is not None:
        offs = [int(o) for o in config.history_offsets]
    else:
        offs = list(range(-config.horizon, 0, config.horizon_skip))
    _check_len("history_offsets", offs, config)
    return offs


def future_offsets(config: PredictorConfig) -> list[int]:
    """Env-step offsets of the predicted frames."""
    if config.future_offsets is not None:
        offs = [int(o) for o in config.future_offsets]
    else:
        offs = list(range(0, config.horizon, config.horizon_skip))
    _check_len("future_offsets", offs, config)
    return offs


def action_offsets(config: PredictorConfig) -> list[int]:
    """Env-step offsets of the conditioning actions (the refinement knots)."""
    if config.action_offsets is not None:
        offs = [int(o) for o in config.action_offsets]
    else:
        offs = list(range(0, config.horizon, config.horizon_skip))
    _check_len("action_offsets", offs, config)
    return offs


def _check_len(name: str, offs: list[int], config: PredictorConfig) -> None:
    h = _num_frames(config)
    if len(offs) != h:
        raise ValueError(f"{name} has {len(offs)} entries; expected horizon // horizon_skip = {h}")
    if offs != sorted(offs):
        raise ValueError(f"{name} must be increasing: {offs}")
