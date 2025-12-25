import dataclasses
from typing import Dict
import math

import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision.transforms.functional as TF
from diffusers import AutoencoderKL

from .dit import DiffusionTransformer, MultiViewVideoTransformer


@dataclasses.dataclass
class PredictorConfig:
    in_channel: int = 4
    hidden_size: int = 1024
    num_heads: int = 16
    num_layers: int = 24
    video_depth: int = 12
    horizon: int = 5
    history_len: int = 5
    num_denoise_steps: int = 12
    num_cross_view_layers: int = 2
    primary_image_key: str = "base_0_rgb"
    ignore_image_keys: list = dataclasses.field(default_factory=list)

    action_dim: int = 7
    action_horizon: int = 10
    max_token_len: int = 100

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
            "stabilityai/sd-vae-ft-mse",
            torch_dtype=config.dtype
        ).to(config.device)
        self._vae.eval()
        # Freeze VAE parameters
        for param in self._vae.parameters():
            param.requires_grad = False
        self._vae_scaling_factor = self._vae.config.scaling_factor

        # Video encoder for multi-view processing
        self._video_encoder = MultiViewVideoTransformer(
            in_channel=config.in_channel,
            dim=config.hidden_size,
            depth=config.video_depth,
            num_heads=config.num_heads,
            num_cross_attn_layers=config.num_cross_view_layers,
        ).to(config.device)

        # Action embedder
        self._action_embedder = nn.Linear(config.action_dim, config.hidden_size).to(config.device)

        # Diffusion transformer
        self._diffusion_transformer = DiffusionTransformer(
            in_channel=config.in_channel,
            hidden_size=config.hidden_size,
            num_heads=config.num_heads,
            n_layers=config.num_layers,
        ).to(config.device)

    def _apply_augmentations(
            self, images: torch.Tensor, key: str
    ) -> torch.Tensor:
        """Apply augmentations to images during training.

        Args:
            images: [B, H, W, C] in range [0, 1]
            key: The observation key (used to determine augmentation type)

        Returns:
            augmented_images: [B, H, W, C] in range [0, 1]
        """
        b, h, w, c = images.shape
        # Convert to NCHW for torchvision transforms
        images = images.permute(0, 3, 1, 2)  # [B, C, H, W]

        augmented = []
        for i in range(b):
            img = images[i]  # [C, H, W]

            if "wrist" not in key:
                # Random crop to 95% then resize back
                crop_h, crop_w = int(h * 0.95), int(w * 0.95)
                top = torch.randint(0, h - crop_h + 1, (1,)).item()
                left = torch.randint(0, w - crop_w + 1, (1,)).item()
                img = TF.crop(img, top, left, crop_h, crop_w)
                img = TF.resize(img, [h, w], antialias=True)

                # Random rotation between -5 and 5 degrees
                angle = torch.empty(1).uniform_(-5, 5).item()
                img = TF.rotate(img, angle)

            # Color jitter
            brightness_factor = 1.0 + torch.empty(1).uniform_(-0.3, 0.3).item()
            contrast_factor = 1.0 + torch.empty(1).uniform_(-0.4, 0.4).item()
            saturation_factor = 1.0 + torch.empty(1).uniform_(-0.5, 0.5).item()

            img = TF.adjust_brightness(img, brightness_factor)
            img = TF.adjust_contrast(img, contrast_factor)
            img = TF.adjust_saturation(img, saturation_factor)

            augmented.append(img)

        images = torch.stack(augmented, dim=0)  # [B, C, H, W]
        # Convert back to NHWC
        images = images.permute(0, 2, 3, 1)  # [B, H, W, C]
        # Clamp to valid range
        images = torch.clamp(images, 0.0, 1.0)
        return images

    def _encode_with_vae(self, images: torch.Tensor) -> torch.Tensor:
        """Encode images using the VAE encoder.

        Args:
            images: [B, H, W, C] in range [0, 1]

        Returns:
            latents: [B, C, H', W']
        """
        # Convert to NCHW format and normalize to [-1, 1]
        images = images.permute(0, 3, 1, 2)  # [B, C, H, W]
        images = images * 2.0 - 1.0

        with torch.no_grad():
            posterior = self._vae.encode(images).latent_dist
            latents = posterior.sample()
            latents = latents * self._vae_scaling_factor

        return latents

    def embed_inputs_multi_view(
            self,
            observation: Dict[str, torch.Tensor],
            train: bool = False,
    ) -> tuple[list[torch.Tensor], torch.Tensor]:
        """
        Encode all available camera views and return embeddings.

        Args:
            observation: Dict mapping view names to images [B, H, W, C]

        Returns:
            Tuple of:
                - List of embeddings for all views, each [B, N, C]
                - Primary view embedding for loss computation [B, N, C]
        """
        all_embeddings = []
        primary_embedding = None

        # Sort keys to ensure consistent ordering (primary key first)
        image_keys = sorted(
            observation.keys(),
            key=lambda k: (k != self._primary_image_key, k)
        )

        for key in image_keys:
            if key in self._ignore_image_keys:
                continue

            images = observation[key]

            # Apply augmentations during training
            if train:
                images = self._apply_augmentations(images, key)

            embedding = self._encode_with_vae(images)

            # Reshape: [B, C, H', W'] -> [B, N, C] where N = H' * W'
            b, c, h, w = embedding.shape
            embedding = embedding.permute(0, 2, 3, 1).reshape(b, -1, c)  # [B, N, C]

            all_embeddings.append(embedding)

            if key == self._primary_image_key:
                primary_embedding = embedding

        if primary_embedding is None:
            primary_embedding = all_embeddings[0]

        return all_embeddings, primary_embedding

    def compute_loss(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor,
            train: bool = True,
    ) -> torch.Tensor:
        """
        Compute training loss for video prediction.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            train: Whether in training mode

        Returns:
            loss: Scalar loss value
        """
        b = actions.shape[0]
        t = self._action_horizon

        # Multi-view path: encode all views
        all_view_embeddings, primary_embedding = self.embed_inputs_multi_view(
            observation, train=train
        )

        # Reshape embeddings to [B, T, N, C] format
        view_embeddings_reshaped = []
        for emb in all_view_embeddings:
            emb_reshaped = emb.reshape(b, t, -1, self.config.in_channel)
            view_embeddings_reshaped.append(emb_reshaped)

        primary_embedding = primary_embedding.reshape(b, t, -1, self.config.in_channel)

        # Extract history portion for each view
        history_views = [v[:, :self._history_len] for v in view_embeddings_reshaped]

        # Get history features using multi-view encoder
        history_features = self._video_encoder(history_views)

        # Future is only from primary view (for loss computation)
        future = primary_embedding[:, self._history_len:]

        if actions is not None:
            action_window = actions[:, self._history_len:]
            action_features = self._action_embedder(action_window)
        else:
            action_features = None

        # Generate noise and timesteps
        noise = torch.randn_like(future)
        timestep = torch.rand(b, device=future.device) * 0.96 + 0.02  # [0.02, 0.98]

        # Flow matching training
        t_expanded = timestep[:, None, None, None]
        x_t = (1 - t_expanded) * noise + t_expanded * future
        target_velocity = future - noise

        v_pred = self._diffusion_transformer(
            x_noisy=x_t,
            history_features=history_features,
            action_tokens=action_features,
            timestep=timestep,
        )

        loss = F.mse_loss(v_pred, target_velocity)
        return loss

    def _decode_with_vae(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode latents back to images using the VAE decoder.

        Args:
            latents: [B, T, N, C] where N = H' * W'

        Returns:
            images: [B, T, H, W, C] in range [0, 1]
        """
        b, t, n, c = latents.shape

        # Infer spatial dimensions (assuming square latent space)
        h_latent = int(math.sqrt(n))
        w_latent = h_latent
        if h_latent * w_latent != n:
            raise ValueError(
                f"Cannot reshape flattened spatial dim {n} to square. "
                f"Expected perfect square."
            )

        # Reshape to [B, T, H', W', C]
        latents = latents.reshape(b, t, h_latent, w_latent, c)

        # Flatten batch and time
        latents_flat = latents.reshape(-1, h_latent, w_latent, c)

        # Scale latents back
        latents_flat = latents_flat / self._vae_scaling_factor

        # Convert to NCHW format
        latents_flat = latents_flat.permute(0, 3, 1, 2)

        # Decode
        with torch.no_grad():
            decoded = self._vae.decode(latents_flat).sample

        # Convert back to NHWC and normalize to [0, 1]
        decoded = decoded.permute(0, 2, 3, 1)
        decoded = (decoded + 1.0) / 2.0
        decoded = torch.clamp(decoded, 0.0, 1.0)

        # Reshape back to include time dimension
        decoded = decoded.reshape(b, t, *decoded.shape[1:])

        return decoded

    def predict_future(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor,
            decode_to_images: bool = False,
    ) -> torch.Tensor:
        """Predict future states using flow matching inference.

        Args:
            observation: Dict mapping view names to images [B*T, H, W, C]
            actions: Action sequence [B, T, action_dim]
            decode_to_images: Whether to decode latents to images

        Returns:
            predictions: Either latents [B, horizon, N, C] or images [B, horizon, H, W, C]
        """
        b = actions.shape[0]
        t = self._action_horizon

        all_view_embeddings, primary_embedding = self.embed_inputs_multi_view(
            observation, train=False
        )

        view_embeddings_reshaped = []
        for emb in all_view_embeddings:
            emb_reshaped = emb.reshape(b, t, -1, self.config.in_channel)
            view_embeddings_reshaped.append(emb_reshaped)

        primary_embedding = primary_embedding.reshape(b, t, -1, self.config.in_channel)
        _, _, N, C = primary_embedding.shape

        history_views = [v[:, :self._history_len] for v in view_embeddings_reshaped]
        history_features = self._video_encoder(history_views)

        if actions is not None:
            action_window = actions[
                :, self._history_len: self._history_len + self._horizon
            ]
            action_features = self._action_embedder(action_window)
        else:
            action_features = None

        # Initialize with noise
        x_t = torch.randn(b, self._horizon, N, C, device=primary_embedding.device)

        num_steps = self._num_denoise_steps
        step_size = 1.0 / num_steps
        timesteps = torch.linspace(0.0, 1.0 - step_size, num_steps, device=x_t.device)

        # Choose solver based on num_denoise_steps
        use_heun = num_steps >= 10

        if use_heun:
            # Heun's method (second-order)
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t.device)
                t_next_batch = torch.full((b,), min(timestep + step_size, 1.0), device=x_t.device)

                # Predictor: Euler step
                k1 = self._diffusion_transformer(
                    x_noisy=x_t,
                    history_features=history_features,
                    action_tokens=action_features,
                    timestep=t_batch,
                )
                x_pred = x_t + k1 * step_size

                # Corrector: average slopes
                k2 = self._diffusion_transformer(
                    x_noisy=x_pred,
                    history_features=history_features,
                    action_tokens=action_features,
                    timestep=t_next_batch,
                )
                x_t = x_t + (k1 + k2) * (step_size / 2.0)
        else:
            # Euler method (first-order)
            for timestep in timesteps:
                t_batch = torch.full((b,), timestep, device=x_t.device)
                v_pred = self._diffusion_transformer(
                    x_noisy=x_t,
                    history_features=history_features,
                    action_tokens=action_features,
                    timestep=t_batch,
                )
                x_t = x_t + v_pred * step_size

        predicted_latents = x_t

        if decode_to_images:
            return self._decode_with_vae(predicted_latents)
        return predicted_latents

    def get_trainable_parameters(self):
        """Get parameters that should be trained (excluding frozen VAE)."""
        trainable_params = []
        for name, param in self.named_parameters():
            if not name.startswith('_vae'):
                trainable_params.append(param)
        return trainable_params
