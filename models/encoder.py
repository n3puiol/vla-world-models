import math
import torch
from diffusers import AutoencoderKL
from torch import nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor

from models import PredictorConfig


class VAEEncoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        self.vae = AutoencoderKL.from_pretrained(
            config.vae_repo,
        )
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad = False
        self.vae_scaling_factor = self.vae.config.scaling_factor

    def forward(self, x: torch.Tensor):
        b, t, h, w, c = x.shape
        inputs = x.permute(0, 1, 4, 2, 3)  # B, T, C, H, W
        inputs = inputs.view(b * t, c, h, w)
        inputs = inputs.to(memory_format=torch.channels_last)
        with torch.no_grad():
            posterior = self.vae.encode(inputs).latent_dist
            latents = posterior.mode().contiguous()
            latents = latents * self.vae.config.scaling_factor

        _, c, h_latent, w_latent = latents.shape
        latents = latents.view(b, t, c, h_latent * w_latent)
        latents = latents.permute(0, 1, 3, 2)  # B, T, N, C

        return latents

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
        z = z.to(memory_format=torch.channels_last)
        z = z / self.vae_scaling_factor

        with torch.no_grad():
            decoded = self.vae.decode(z).sample.contiguous()

        _, c_decoded, h_decoded, w_decoded = decoded.shape
        decoded = decoded.reshape(b, t, c_decoded, h_decoded, w_decoded)
        decoded = decoded.permute(0, 1, 3, 4, 2)  # B, T, H, W, C

        return decoded


class VJEPA2Encoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        self._vjepa = AutoModel.from_pretrained(
            config.vjepa_repo,
        )
        self._vjepa_processor = AutoVideoProcessor.from_pretrained(config.vjepa_repo)
        self._vjepa.eval()
        for param in self._vjepa.parameters():
            param.requires_grad = False

        self._patch_size = int(self._vjepa.config.patch_size)  # 16
        self._tubelet_size = int(self._vjepa.config.tubelet_size)  # 2
        self._vae_resolution = config.vae_resolution

    def forward(self, x: torch.Tensor):
        b, t, h, w, c = x.shape

        inputs = x.permute(0, 1, 4, 2, 3)  # B, T, C, H, W

        # Convert from [-1, 1] to [0, 255] uint8 for processor
        inputs = ((inputs + 1.0) / 2.0 * 255).clamp(0, 255).to(torch.uint8)
        inputs = [video for video in inputs]
        processed = self._vjepa_processor(inputs, return_tensors="pt").to(
            device=x.device
        )

        with torch.no_grad():
            hidden_states = self._vjepa.get_vision_features(**processed)  # [B, N, C]

        hidden_states_4d = hidden_states.view(
            b,
            t // self._tubelet_size,
            self._patch_size,
            self._patch_size,
            hidden_states.shape[-1],
        )
        # Decouple temporal and spatial interpolation
        h = hidden_states_4d.float().permute(0, 4, 1, 2, 3)  # B, D, T//2, P, P
        # Temporal: nearest-neighbor to preserve sharp frame boundaries
        h = F.interpolate(
            h,
            size=(t, self._patch_size, self._patch_size),
            mode="nearest",
        )
        # Spatial: bilinear per-frame upsample (16 -> 28)
        _, d, _, _, _ = h.shape
        h = h.reshape(b * t, d, self._patch_size, self._patch_size)
        h = F.interpolate(
            h,
            size=(self._vae_resolution, self._vae_resolution),
            mode="bilinear",
            align_corners=False,
        )
        hidden_states_4d_interp = h.reshape(
            b, t, d, self._vae_resolution, self._vae_resolution
        ).permute(
            0, 1, 3, 4, 2
        )  # B, T, P, P, D
        hidden_states_4d_interp = hidden_states_4d_interp.view(
            b, t, self._vae_resolution * self._vae_resolution, hidden_states.shape[-1]
        )
        return hidden_states_4d_interp


class DINOv3Encoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        self._model = AutoModel.from_pretrained(config.dino_repo)
        self._processor = AutoImageProcessor.from_pretrained(config.dino_repo)
        self._model.eval()
        for param in self._model.parameters():
            param.requires_grad = False

        self._patch_size = int(self._model.config.patch_size)
        self._hidden_size = int(self._model.config.hidden_size)
        # Number of special tokens (CLS + registers) to strip
        self._num_register_tokens = getattr(self._model.config, "num_register_tokens", 0)
        self._num_prefix_tokens = 1 + self._num_register_tokens  # 1 CLS + registers
        self._vae_resolution = config.vae_resolution

    @torch.compiler.disable
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode frames independently through DINOv3.

        Args:
            x: Images [B, T, H, W, C] in [-1, 1] float

        Returns:
            Features [B, T, vae_resolution², hidden_size]
        """
        b, t, h, w, c = x.shape
        inputs = x.permute(0, 1, 4, 2, 3)  # B, T, C, H, W

        # Convert from [-1, 1] to [0, 255] uint8 for processor
        inputs = ((inputs + 1.0) / 2.0 * 255).clamp(0, 255).to(torch.uint8)
        inputs = inputs.reshape(b * t, c, h, w)
        # Processor expects list of PIL or [C, H, W] tensors
        processed = self._processor(
            images=[img for img in inputs], return_tensors="pt"
        ).to(device=x.device)

        with torch.no_grad():
            hidden_states = self._model(**processed).last_hidden_state  # [B*T, 1+reg+N, D]

        # Strip CLS and register tokens, keep only patch tokens
        patch_tokens = hidden_states[:, self._num_prefix_tokens:]  # [B*T, N_patches, D]

        # Reshape to spatial grid and interpolate to vae_resolution
        n_patches = patch_tokens.shape[1]
        grid_size = int(math.sqrt(n_patches))
        d = patch_tokens.shape[-1]
        h_feat = patch_tokens.reshape(b * t, grid_size, grid_size, d)
        h_feat = h_feat.permute(0, 3, 1, 2)  # [B*T, D, grid, grid]
        h_feat = F.interpolate(
            h_feat.float(),
            size=(self._vae_resolution, self._vae_resolution),
            mode="bilinear",
            align_corners=False,
        )
        # [B*T, D, vae_res, vae_res] -> [B, T, vae_res², D]
        h_feat = h_feat.reshape(b, t, d, self._vae_resolution * self._vae_resolution)
        h_feat = h_feat.permute(0, 1, 3, 2)  # [B, T, N, D]
        return h_feat


class XVLAEncoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        # Florence2 is a custom implementation in lerobot, not in HF transformers
        from lerobot.policies.xvla.modeling_xvla import XVLAPolicy

        # Load full policy, extract Florence2 VLM, then free the rest
        policy = XVLAPolicy.from_pretrained(config.xvla_model_name)
        self._vlm = policy.model.vlm  # Florence2ForConditionalGeneration

        # Free memory: delete language model and the rest of the policy
        if hasattr(self._vlm, "language_model"):
            del self._vlm.language_model
        del policy

        # Freeze all params
        self._vlm.eval()
        for param in self._vlm.parameters():
            param.requires_grad = False

        # Determine output dims via dummy forward through the vision pipeline
        with torch.no_grad():
            device = next(self._vlm.parameters()).device
            dummy = torch.zeros(1, 3, 512, 512, device=device)
            out = self._vlm._encode_image(dummy)
            self._output_channels = out.shape[-1]  # 1024
            self._num_tokens = out.shape[1]

    @property
    def output_channels(self) -> int:
        return self._output_channels

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode images through Florence2 DaViT vision backbone.

        Args:
            x: Images [B, T, H, W, C] in [-1, 1] float

        Returns:
            Embeddings [B, T, num_tokens, output_channels]
        """
        b, t, h, w, c = x.shape
        inputs = x.permute(0, 1, 4, 2, 3)  # B, T, C, H, W
        inputs = inputs.reshape(b * t, c, h, w)

        with torch.no_grad():
            emb = self._vlm._encode_image(inputs)  # [B*T, num_tokens, 1024]

        emb = emb.view(b, t, emb.shape[-2], emb.shape[-1])  # B, T, N, D
        return emb


class SmolVLAEncoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        from transformers import SmolVLMForConditionalGeneration

        vlm = SmolVLMForConditionalGeneration.from_pretrained(
            config.vlm_model_name,
            torch_dtype=torch.float32,
        )
        self.vision_model = vlm.model.vision_model
        self.connector = vlm.model.connector
        del vlm

        self.vision_model.eval()
        self.connector.eval()
        for param in self.vision_model.parameters():
            param.requires_grad = False
        for param in self.connector.parameters():
            param.requires_grad = False

        # Run a dummy forward to determine output_channels dynamically
        with torch.no_grad():
            dummy = torch.zeros(1, 3, 384, 384)
            vis_out = self.vision_model(dummy).last_hidden_state  # [1, N_patches, D_vis]
            conn_out = self.connector(vis_out)  # [1, N_tokens, D_conn]
            self._output_channels = conn_out.shape[-1]
            self._num_tokens = conn_out.shape[1]

    @property
    def output_channels(self) -> int:
        return self._output_channels

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode images through SigLIP vision model + VLM connector.

        Args:
            x: Images [B, T, H, W, C] in [-1, 1] float

        Returns:
            Embeddings [B, T, num_tokens, output_channels]
        """
        b, t, h, w, c = x.shape
        inputs = x.permute(0, 1, 4, 2, 3)  # B, T, C, H, W
        inputs = inputs.reshape(b * t, c, h, w)

        # Resize to 384x384 expected by SigLIP vision encoder / SmolVLM connector
        if h != 384 or w != 384:
            inputs = F.interpolate(inputs, size=(384, 384), mode="bilinear", align_corners=False)

        with torch.no_grad():
            vis_out = self.vision_model(inputs).last_hidden_state  # [B*T, N_patches, D_vis]
            emb = self.connector(vis_out)  # [B*T, num_tokens, output_channels]

        emb = emb.view(b, t, emb.shape[-2], emb.shape[-1])  # B, T, N, D
        return emb
