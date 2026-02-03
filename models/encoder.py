import math
import torch
from diffusers import AutoencoderKL
from torch import nn
import torch.nn.functional as F
from transformers import AutoModel, AutoVideoProcessor

from models import PredictorConfig


class ImageEncoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        # Use FP16 for frozen VAE to save VRAM
        self.vae = AutoencoderKL.from_pretrained(
            config.vae_repo,
            # torch_dtype=torch.float16
        ).to(config.device)
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False
        self.vae_scaling_factor = self.vae.config.scaling_factor

    def forward(self, x: torch.Tensor):
        b, t, c, h, w = x.shape
        inputs = x.view(b * t, c, h, w).to(torch.float16)  # Cast to FP16 for VAE
        with torch.no_grad():
            posterior = self.vae.encode(inputs).latent_dist
            latents = posterior.sample()
            latents = latents * self.vae.config.scaling_factor

        _, c, h_latent, w_latent = latents.shape
        latents = latents.view(b, t, c, h_latent * w_latent)
        latents = latents.permute(0, 1, 3, 2)  # B, T, N, C

        return latents.to(torch.float32)  # Return FP32 for downstream processing

    def decode(self, z):
        b, t, n, c = z.shape
        h_latent = int(math.sqrt(n))
        w_latent = h_latent
        if h_latent * w_latent != n:
            raise ValueError(
                f"Cannot reshape flattened spatial dim {n} to square. "
                f"Expected perfect square."
            )

        z = z.permute(0, 1, 3, 2)  # B, T, C, N
        z = z.reshape(b * t, c, h_latent, w_latent)
        z = z / self.vae_scaling_factor
        z = z.to(torch.float16)  # Cast to FP16 for VAE

        with torch.no_grad():
            decoded = self.vae.decode(z).sample

        _, c_decoded, h_decoded, w_decoded = decoded.shape
        decoded = decoded.reshape(b, t, c_decoded, h_decoded, w_decoded)
        decoded = decoded.permute(0, 1, 3, 4, 2)  # B, T, H, W, C

        return decoded.to(torch.float32)  # Return FP32


class VideoEncoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        # Use FP16 for frozen VJEPA to save VRAM
        self._vjepa = AutoModel.from_pretrained(
            config.vjepa_repo,
            # dtype=torch.float16
        ).to(config.device)
        self._vjepa_processor = AutoVideoProcessor.from_pretrained(config.vjepa_repo)
        self._vjepa.eval()
        for param in self._vjepa.parameters():
            param.requires_grad = False

        self._patch_size = int(self._vjepa.config.patch_size)  # 16
        self._tubelet_size = int(self._vjepa.config.tubelet_size)  # 2
        self._vae_resolution = config.vae_resolution

    def forward(self, x: torch.Tensor):
        b, t, h, w, c = x.shape

        # Convert from [-1, 1] to [0, 255] uint8 for processor
        inputs = ((x + 1.0) / 2.0 * 255).clamp(0, 255).to(torch.uint8)

        # Batch process all videos at once
        # Convert to list of videos for the processor
        videos = [inputs[i] for i in range(b)]  # List of [T, H, W, C] tensors

        # Process all videos in a single call
        processed = self._vjepa_processor(videos, return_tensors="pt")
        # Cast to FP16 for VJEPA
        processed = {
            k: v.to(device=x.device, dtype=torch.float16) if v.is_floating_point() else v.to(x.device)
            for k, v in processed.items()
        }

        with torch.no_grad():
            hidden_states = self._vjepa.get_vision_features(**processed)  # [B, N, C]

        hidden_states_4d = hidden_states.view(b, t // self._tubelet_size, self._patch_size, self._patch_size,
                                              hidden_states.shape[-1])

        # Cast to float32 for interpolation (more stable)
        hidden_states_4d_interp = F.interpolate(
            hidden_states_4d.float().permute(0, 4, 1, 2, 3),  # B, D, T, P, P
            size=(t, self._vae_resolution, self._vae_resolution,),
            mode='trilinear',
            align_corners=False
        ).permute(0, 2, 3, 4, 1)  # B, T, P, P, D
        hidden_states_4d_interp = hidden_states_4d_interp.view(b, t, self._vae_resolution * self._vae_resolution,
                                                               hidden_states.shape[-1])

        # First: spatial upsampling per temporal token (bilinear)
        # hidden_states_4d = hidden_states.view(
        #     b, t // self._tubelet_size, self._patch_size, self._patch_size, -1
        # )
        # hidden_states_4d = F.interpolate(
        #     hidden_states_4d.float().permute(0, 1, 4, 2, 3).reshape(
        #         b * (t // self._tubelet_size), -1, self._patch_size, self._patch_size
        #     ),  # (B*T', D, P, P)
        #     size=(self._vae_resolution, self._vae_resolution),
        #     mode='bilinear',
        #     align_corners=False
        # ).reshape(b, t // self._tubelet_size, -1, self._vae_resolution, self._vae_resolution)
        # # (B, T', D, H, W)
        #
        # # Second: temporal upsampling (linear or nearest)
        # hidden_states_4d = F.interpolate(
        #     hidden_states_4d,  # (B, T', D, H, W) - interpolate along dim 1
        #     size=(t, self._vae_resolution, self._vae_resolution),
        #     mode='nearest'  # or use a 1D linear interp separately
        # ).permute(0, 2, 3, 4, 1)  # (B, T, H, W, D)

        return hidden_states_4d_interp  # Already float32 from interpolation
