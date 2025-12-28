import dataclasses
from typing import Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
from diffusers import AutoencoderKL
from transformers import AutoVideoProcessor, AutoModel

from .dit import DiffusionTransformer
from .utils import apply_augmentations


@dataclasses.dataclass
class PredictorConfig:
    in_channel: int = 4
    hidden_size: int = 1024
    num_heads: int = 16
    num_layers: int = 24
    horizon: int = 5
    history_len: int = 5
    num_denoise_steps: int = 12
    primary_image_key: str = "image"
    ignore_image_keys: list = dataclasses.field(default_factory=list)

    # VJEPA2 config
    vjepa_repo: str = "facebook/vjepa2-vitl-fpc64-256"
    vjepa_dim: int = 1024  # Output dim of VJEPA2 ViT-L

    action_dim: int = 7
    state_dim: int = 14  # Robot proprioception dimension (joint positions + gripper)
    action_horizon: int = 10
    max_token_len: int = 100

    # Device configuration
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    dtype: torch.dtype = torch.float32


class VAEVJEPACrossAttention(nn.Module):
    """Cross-attention block for fusing VAE and VJEPA2 features."""

    def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm_vae = nn.LayerNorm(dim, eps=1e-6)
        self.norm_vjepa = nn.LayerNorm(dim, eps=1e-6)
        self.cross_attn = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            batch_first=True,
        )
        self.norm_out = nn.LayerNorm(dim, eps=1e-6)
        self.mlp = nn.Sequential(
            nn.Linear(dim, int(dim * mlp_ratio)),
            nn.GELU(),
            nn.Linear(int(dim * mlp_ratio), dim),
        )

    def forward(
            self,
            vae_features: torch.Tensor,
            vjepa_features: torch.Tensor,
    ) -> torch.Tensor:
        """
        Args:
            vae_features: [B, N_vae, C] - VAE encoded features (query)
            vjepa_features: [B, N_vjepa, C] - VJEPA2 encoded features (key/value)

        Returns:
            fused_features: [B, N_vae, C]
        """
        # Cross-attention: VAE features attend to VJEPA features
        vae_norm = self.norm_vae(vae_features)
        vjepa_norm = self.norm_vjepa(vjepa_features)

        attn_out, _ = self.cross_attn(
            vae_norm, vjepa_norm, vjepa_norm, need_weights=False
        )
        vae_features = vae_features + attn_out

        # MLP
        vae_features = vae_features + self.mlp(self.norm_out(vae_features))

        return vae_features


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
            "stabilityai/sd-vae-ft-mse",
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
        self._vae_vjepa_cross_attn = nn.ModuleList([
            VAEVJEPACrossAttention(config.hidden_size, config.num_heads)
            for _ in range(2)
        ]).to(config.device)

        # Action embedder
        # self._action_embedder = nn.Linear(config.action_dim, config.hidden_size).to(config.device)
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

        # Diffusion transformer
        self._diffusion_transformer = DiffusionTransformer(
            in_channel=config.in_channel,
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            n_layers=config.num_layers,
        ).to(config.device)

        # VAE-to-VJEPA projection: maps predicted VAE latents to VJEPA feature space
        # This allows gradient flow for the vjepa_loss without going through frozen decoders
        self._vae_to_vjepa_proj = nn.Sequential(
            nn.Linear(config.in_channel, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.hidden_size),
            nn.SiLU(),
            nn.Linear(config.hidden_size, config.vjepa_dim),
        ).to(config.device)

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
            train: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int]:
        """
        Encode observations using VAE and VJEPA2, then fuse with cross-attention.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C] in [-1, 1]
            train: Whether in training mode (apply augmentations)

        Returns:
            Tuple of:
                - fused_history_features: [B, history_len * N_vae, hidden_size]
                - primary_embedding: [B, T, N_vae, in_channel] for all timesteps
                - n_vae: Number of VAE spatial tokens
        """
        # Get primary view images
        primary_images = observation[self._primary_image_key]  # [B*T, H, W, C]

        if train:
            primary_images = apply_augmentations(primary_images, self._primary_image_key)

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
        future_images = images[:, self._history_len:]  # [B, future_len, H, W, C]

        # Encode history with VJEPA2
        vjepa_history = self._encode_with_vjepa(history_images)  # [B, N_vjepa, vjepa_dim]
        vjepa_future = self._encode_with_vjepa(future_images)  # [B, N_vjepa, vjepa_dim]

        # Fuse VAE history features with VJEPA2 features
        vae_history = vae_latents[:, :self._history_len]  # [B, history_len, N_vae, C]
        fused_history = self._fuse_vae_vjepa(vae_history, vjepa_history)

        return fused_history, vae_latents, vjepa_future, n_vae

    def compute_loss(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor,
            state: torch.Tensor = None,
            train: bool = True,
    ) -> Dict[str, torch.Tensor]:
        """
        Compute training loss for video prediction.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]
            train: Whether in training mode

        Returns:
            Dict with 'loss' (combined), 'vae_loss', and 'vjepa_loss'
        """
        b = actions.shape[0]

        # Encode with VAE + VJEPA2 fusion
        history_features, vae_latents, vjepa_future, n_vae = self.embed_inputs(observation, train=train)

        # Future VAE latents (target for prediction)
        future = vae_latents[:, self._history_len:]  # [B, horizon, N_vae, C]

        # Action features
        if actions is not None:
            action_window = actions[:, self._history_len:]
            action_features = self._action_embedder(action_window)
        else:
            action_features = None

        # State features - embed as a single token [B, 1, hidden_size]
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)  # [B, 1, hidden_size]
        else:
            state_features = None

        # Generate noise and timesteps
        noise = torch.randn_like(future)
        timestep = torch.rand(b, device=future.device) * 0.96 + 0.02

        # Flow matching training
        t_expanded = timestep[:, None, None, None]
        x_t = (1 - t_expanded) * noise + t_expanded * future
        target_velocity = future - noise

        v_pred = self._diffusion_transformer(
            x_noisy=x_t,
            history_features=history_features,
            action_tokens=action_features,
            state_tokens=state_features,
            timestep=timestep,
        )

        vae_loss = F.mse_loss(v_pred, target_velocity)

        # VJEPA loss: project predicted VAE latents to VJEPA space
        # Reconstruct predicted x_1 from x_t and v_pred: x_1 = x_t + (1-t) * v
        x_1_pred = x_t + (1 - t_expanded) * v_pred  # [B, horizon, N_vae, C]

        # Project predicted VAE latents to VJEPA feature space
        # Flatten spatial dims, project, then pool to match VJEPA output shape
        b, horizon, n_vae, c = x_1_pred.shape
        x_1_flat = x_1_pred.reshape(b, horizon * n_vae, c)  # [B, horizon*N_vae, C]
        vjepa_pred = self._vae_to_vjepa_proj(x_1_flat)  # [B, horizon*N_vae, vjepa_dim]

        # Pool to get [B, vjepa_dim] and compare with pooled future VJEPA features
        vjepa_pred_pooled = vjepa_pred.mean(dim=1)  # [B, vjepa_dim]
        vjepa_future_pooled = vjepa_future.mean(dim=1)  # [B, vjepa_dim]

        vjepa_loss = F.mse_loss(vjepa_pred_pooled, vjepa_future_pooled)

        loss = vae_loss + vjepa_loss

        return {
            'loss': loss,
            'vae_loss': vae_loss,
            'vjepa_loss': vjepa_loss,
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
            actions: torch.Tensor,
            state: torch.Tensor = None,
            decode_to_images: bool = False,
    ) -> torch.Tensor:
        """Predict future states using flow matching inference.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            state: Robot proprioception state [B, state_dim]
            decode_to_images: Whether to decode latents to images

        Returns:
            predictions: Either latents [B, horizon, N, C] or images [B, horizon, H, W, C]
        """
        b = actions.shape[0]

        # Encode with VAE + VJEPA2 fusion
        history_features, vae_latents, vjepa_future, n_vae = self.embed_inputs(observation, train=False)

        c = self.config.in_channel

        # Action features
        if actions is not None:
            action_window = actions[:, self._history_len:self._history_len + self._horizon]
            action_features = self._action_embedder(action_window)
        else:
            action_features = None

        # State features - embed as a single token [B, 1, hidden_size]
        if state is not None:
            state_features = self._state_embedder(state).unsqueeze(1)  # [B, 1, hidden_size]
        else:
            state_features = None

        # Initialize with noise
        x_t = torch.randn(b, self._horizon, n_vae, c, device=vae_latents.device)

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

        predicted_latents = x_t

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