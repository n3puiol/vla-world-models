import dataclasses
from typing import Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from transformers import AutoVideoProcessor, AutoModel

from .dit import DiffusionTransformer
from .fusion import Fusion


@dataclasses.dataclass
class PredictorConfig:
    in_channel: int = 4
    hidden_size: int = 1024  # Also used as vjepa_dim (must match VJEPA output dim)
    num_heads: int = 16
    num_layers: int = 24
    horizon: int = 5
    history_len: int = 5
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
    action_horizon: int = 10
    max_token_len: int = 100

    # Loss weights for dual prediction
    vae_loss_weight: float = 1.0
    vjepa_loss_weight: float = 1.0

    # Device configuration
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32


class Predictor(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        self.config = config
        self._primary_image_key = config.primary_image_key
        self._ignore_image_keys = config.ignore_image_keys

        self._action_horizon = config.action_horizon
        self._horizon = config.horizon
        self._history_len = config.history_len
        self._num_denoise_steps = config.num_denoise_steps

        # Load VAE
        self._vae = AutoencoderKL.from_pretrained(
            config.vae_repo,
            torch_dtype=config.dtype
        ).to(config.device)
        self._vae.eval()
        for param in self._vae.parameters():
            param.requires_grad = False
        self._vae_scaling_factor = self._vae.config.scaling_factor

        # Load VJEPA2
        self._vjepa = AutoModel.from_pretrained(config.vjepa_repo).to(config.device)
        self._vjepa_processor = AutoVideoProcessor.from_pretrained(config.vjepa_repo)
        self._vjepa.eval()
        for param in self._vjepa.parameters():
            param.requires_grad = False

        # Project VAE latents (4 channels) to hidden_size
        self._vae_proj = nn.Linear(config.in_channel, config.hidden_size).to(config.device)

        # Cross-attention layers for fusing VAE and VJEPA2 features
        self._vae_vjepa_cross_attn = nn.ModuleList(
            [Fusion(config.hidden_size, config.num_heads).to(config.device) for _ in range(config.num_fusion_layers)]
        )

        # Action embedder
        self._action_embedder = nn.Sequential(
            nn.Linear(config.action_dim, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        ).to(config.device)

        # State embedder - embeds robot proprioception as a conditioning token
        self._state_embedder = nn.Sequential(
            nn.Linear(config.state_dim, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
        ).to(config.device)

        # Diffusion transformer operates in fused hidden_size space
        self._diffusion_transformer = DiffusionTransformer(
            in_channel=config.in_channel,
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            n_layers=config.num_layers,
            fused_mode=True,
        ).to(config.device)

        # Unfuse projections: map from fused space back to individual components
        self._vae_unfuse = nn.Linear(config.hidden_size, config.in_channel).to(config.device)
        self._vjepa_unfuse = nn.Linear(config.hidden_size, config.hidden_size).to(config.device)

    def _encode_with_vae(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images using the VAE encoder.

        Args:
            images: [B, H, W, C] in range [-1, 1]

        Returns:
            latents: [B, C, H', W']
        """
        images = images.permute(0, 3, 1, 2)  # [B, C, H, W]

        with torch.no_grad():
            posterior = self._vae.encode(images).latent_dist
            latents = posterior.sample()
            latents = latents * self._vae_scaling_factor

        return latents

    def _encode_with_vjepa(self, images: torch.Tensor) -> torch.Tensor:
        """Encode video frames using VJEPA2.

        Args:
            images: [B, T, H, W, C] in range [-1, 1]

        Returns:
            features: [B, N, vjepa_dim] where N is number of spatiotemporal tokens
        """
        b, t, h, w, c = images.shape

        # Convert from [-1, 1] to [0, 255] uint8 for processor
        images_uint8 = ((images + 1.0) / 2.0 * 255).clamp(0, 255).to(torch.uint8)

        # Convert to [B, T, C, H, W] format expected by processor
        images_tchw = images_uint8.permute(0, 1, 4, 2, 3)  # [B, T, C, H, W]

        # Process each batch item
        all_features = []
        for i in range(b):
            video = images_tchw[i]  # [T, C, H, W]
            processed = self._vjepa_processor(video, return_tensors="pt")
            processed = {k: v.to(images.device) for k, v in processed.items()}

            with torch.no_grad():
                features = self._vjepa.get_vision_features(**processed)  # [1, N, C]
            all_features.append(features)

        return torch.cat(all_features, dim=0)  # [B, N, vjepa_dim]

    def _fuse_vae_vjepa(
            self,
            vae_features: torch.Tensor,
            vjepa_features: torch.Tensor,
    ) -> torch.Tensor:
        """Fuse VAE and VJEPA2 features using cross-attention.

        Args:
            vae_features: [B, T, N_vae, in_channel] - VAE latents
            vjepa_features: [B, N_vjepa, vjepa_dim] - VJEPA2 features

        Returns:
            fused_features: [B, T * N_vae, hidden_size]
        """
        b, t, n_vae, c = vae_features.shape

        # Project VAE features to hidden_size
        vae_flat = vae_features.reshape(b, t * n_vae, c)  # [B, T*N_vae, in_channel]
        vae_proj = self._vae_proj(vae_flat)  # [B, T*N_vae, hidden_size]

        # Apply cross-attention layers
        fused = vae_proj
        for cross_attn in self._vae_vjepa_cross_attn:
            fused = cross_attn(fused, vjepa_features)

        return fused  # [B, T*N_vae, hidden_size]

    def embed_inputs(
            self,
            observation: Dict[str, torch.Tensor],
            include_future: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor, int]:
        """
        Encode observations using VAE and VJEPA2, then fuse with cross-attention.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C] in [-1, 1]
            include_future: If True, also fuse future frames (for training targets)

        Returns:
            Tuple of:
                - fused_history_features: [B, history_len * N_vae, hidden_size]
                - fused_future_features: [B, horizon * N_vae, hidden_size] or None
                - vae_latents: [B, T, N_vae, in_channel] for all timesteps
                - n_vae: Number of VAE spatial tokens
        """
        # Get primary view images
        primary_images = observation[self._primary_image_key]  # [B*T, H, W, C]

        # Encode with VAE
        vae_latents = self._encode_with_vae(primary_images)  # [B*T, C, H', W']
        bt, c, h_lat, w_lat = vae_latents.shape
        n_vae = h_lat * w_lat

        # Reshape VAE latents
        b = bt // self._action_horizon
        t = self._action_horizon
        vae_latents = vae_latents.permute(0, 2, 3, 1)  # [B*T, H', W', C]
        vae_latents = vae_latents.reshape(b, t, h_lat * w_lat, c)  # [B, T, N_vae, C]

        # Get history frames for VJEPA2
        images = primary_images.reshape(b, t, *primary_images.shape[1:])
        history_images = images[:, :self._history_len]  # [B, history_len, H, W, C]

        # Encode history with VJEPA2
        vjepa_history = self._encode_with_vjepa(history_images)  # [B, N_vjepa, vjepa_dim]

        # Fuse VAE history features with VJEPA2 features
        vae_history = vae_latents[:, :self._history_len]  # [B, history_len, N_vae, C]
        fused_history = self._fuse_vae_vjepa(vae_history, vjepa_history)

        # Optionally fuse future frames for training targets
        fused_future = None
        if include_future:
            future_images = images[:, self._history_len:self._history_len + self._horizon]
            vjepa_future = self._encode_with_vjepa(future_images)  # [B, N_vjepa, vjepa_dim]
            vae_future = vae_latents[:, self._history_len:self._history_len + self._horizon]
            fused_future = self._fuse_vae_vjepa(vae_future, vjepa_future)

        return fused_history, fused_future, vae_latents, n_vae

    def compute_loss(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor = None,
            state: torch.Tensor = None,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss for video prediction in fused VAE+VJEPA space.

        Predicts fused embeddings, then unfuses to compute separate VAE and VJEPA losses.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]

        Returns:
            Dict with 'loss' (total), 'vae_loss', and 'vjepa_loss' values
        """
        b = observation[self._primary_image_key].shape[0] // self._action_horizon

        # Encode with VAE + VJEPA2 fusion (including future for targets)
        history_features, fused_future, vae_latents, n_vae = self.embed_inputs(
            observation, include_future=True
        )

        # Future VAE latents (for VAE loss target)
        vae_future = vae_latents[:, self._history_len:self._history_len + self._horizon]
        # Shape: [B, horizon, N_vae, in_channel]

        # Reshape fused future targets for diffusion: [B, horizon*N_vae, hidden] -> [B, horizon, N_vae, hidden]
        fused_future_4d = fused_future.reshape(b, self._horizon, n_vae, self.config.hidden_size)

        # Action features
        if actions is not None:
            action_window = actions[:, self._history_len:self._history_len + self._horizon]
            action_features = self._action_embedder(action_window)
        else:
            action_features = None

        # State features - embed as a single token [B, 1, hidden_size]
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)
        else:
            state_features = None

        # Generate noise in fused space (hidden_size dimension)
        noise = torch.randn_like(fused_future_4d)
        timestep = torch.rand(b, device=fused_future_4d.device) * 0.96 + 0.02

        # Flow matching training in fused space
        t_expanded = timestep[:, None, None, None]
        x_t = (1 - t_expanded) * noise + t_expanded * fused_future_4d
        target_velocity = fused_future_4d - noise

        # Predict velocity in fused space
        v_pred = self._diffusion_transformer(
            x_noisy=x_t,
            history_features=history_features,
            action_tokens=action_features,
            state_tokens=state_features,
            timestep=timestep,
        )  # [B, horizon, N_vae, hidden_size]

        # Compute predicted fused embeddings at time t=1
        # Using integration: x_1_pred = x_t + v_pred * (1 - t)
        fused_pred = x_t + v_pred * (1 - t_expanded)

        # Unfuse predictions to get VAE and VJEPA components
        vae_pred = self._vae_unfuse(fused_pred)  # [B, horizon, N_vae, in_channel]
        vjepa_pred = self._vjepa_unfuse(fused_pred)  # [B, horizon, N_vae, hidden_size]

        # Compute losses
        # VAE loss: compare unfused VAE prediction to raw VAE latents
        vae_loss = F.mse_loss(vae_pred, vae_future)
        # VJEPA loss: compare unfused VJEPA prediction to fused targets (preserves VJEPA info)
        vjepa_loss = F.mse_loss(vjepa_pred, fused_future_4d)
        # Also include velocity loss for stable flow matching training
        velocity_loss = F.mse_loss(v_pred, target_velocity)

        # Weighted total loss (velocity loss included for flow matching stability)
        total_loss = (
            self.config.vae_loss_weight * vae_loss +
            self.config.vjepa_loss_weight * vjepa_loss +
            velocity_loss
        )

        return {
            "loss": total_loss,
            "vae_loss": vae_loss,
            "vjepa_loss": vjepa_loss,
            "velocity_loss": velocity_loss,
        }

    def _decode_with_vae(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents back to images using the VAE decoder.

        Args:
            latents: [B, T, N, C] where N = H' * W'

        Returns:
            images: [B, T, H, W, C] in range [0, 1]
        """
        b, t, n, c = latents.shape

        h_latent = int(math.sqrt(n))
        w_latent = h_latent
        if h_latent * w_latent != n:
            raise ValueError(
                f"Cannot reshape flattened spatial dim {n} to square. "
                f"Expected perfect square."
            )

        latents = latents.reshape(b, t, h_latent, w_latent, c)
        latents_flat = latents.reshape(-1, h_latent, w_latent, c)
        latents_flat = latents_flat / self._vae_scaling_factor
        latents_flat = latents_flat.permute(0, 3, 1, 2)

        with torch.no_grad():
            decoded = self._vae.decode(latents_flat).sample

        decoded = decoded.permute(0, 2, 3, 1)
        decoded = decoded.reshape(b, t, *decoded.shape[1:])

        return decoded

    def predict_future(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor = None,
            state: torch.Tensor = None,
            decode_to_images: bool = False,
    ) -> torch.Tensor:
        """Predict future states using flow matching inference in fused space.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]
            decode_to_images: Whether to decode latents to images

        Returns:
            predictions: Either latents [B, horizon, N, C] or images [B, horizon, H, W, C]
        """
        b = observation[self._primary_image_key].shape[0] // self._action_horizon

        # Encode with VAE + VJEPA2 fusion (no future needed for inference)
        history_features, _, vae_latents, n_vae = self.embed_inputs(observation, include_future=False)

        # Action features
        if actions is not None:
            action_window = actions[:, self._history_len:self._history_len + self._horizon]
            action_features = self._action_embedder(action_window)
        else:
            action_features = None

        # State features - embed as a single token [B, 1, hidden_size]
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)
        else:
            state_features = None

        # Initialize with noise in fused space (hidden_size dimension)
        x_t = torch.randn(
            b, self._horizon, n_vae, self.config.hidden_size,
            device=vae_latents.device, dtype=vae_latents.dtype
        )

        num_steps = self._num_denoise_steps
        step_size = 1.0 / num_steps
        timesteps = torch.linspace(0.0, 1.0 - step_size, num_steps, device=x_t.device)

        use_heun = num_steps >= 10

        if use_heun:
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t.device)
                t_next_batch = torch.full((b,), min(timestep + step_size, 1.0), device=x_t.device)

                k1 = self._diffusion_transformer(
                    x_noisy=x_t,
                    history_features=history_features,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                )
                x_pred = x_t + k1 * step_size

                k2 = self._diffusion_transformer(
                    x_noisy=x_pred,
                    history_features=history_features,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_next_batch,
                )
                x_t = x_t + (k1 + k2) * (step_size / 2.0)
        else:
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t.device)
                v_pred = self._diffusion_transformer(
                    x_noisy=x_t,
                    history_features=history_features,
                    action_tokens=action_features,
                    state_tokens=state_features,
                    timestep=t_batch,
                )
                x_t = x_t + v_pred * step_size

        # Predicted fused embeddings
        fused_pred = x_t  # [B, horizon, N_vae, hidden_size]

        # Unfuse to get VAE latents for decoding
        predicted_latents = self._vae_unfuse(fused_pred)  # [B, horizon, N_vae, in_channel]

        if decode_to_images:
            return self._decode_with_vae(predicted_latents)
        return predicted_latents

    def get_trainable_parameters(self):
        """Get parameters that should be trained (excluding frozen VAE and VJEPA2)."""
        trainable_params = []
        for name, param in self.named_parameters():
            if not name.startswith('_vae') and not name.startswith('_vjepa'):
                trainable_params.append(param)
        return trainable_params
