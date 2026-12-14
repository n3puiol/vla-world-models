import math
import torch
from diffusers import AutoencoderKL
from torch import nn
import torch.nn.functional as F
from transformers import AutoImageProcessor, AutoModel, AutoVideoProcessor

from models import PredictorConfig

_PI05_VISION_KEY_PREFIX = "model.paligemma_with_expert.paligemma.model."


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


class CNNEncoder(nn.Module):
    """Small trainable conv autoencoder (alternative to the frozen VAE).

    Encodes 224x224 images to a 14x14 latent grid (16x downsample) with
    config.image_channels channels. Trained via reconstruction loss in the
    Predictor; unlike VAEEncoder, forward/decode keep gradients.

    Latents are normalized to zero mean / unit variance per channel using
    running statistics (the trainable analogue of the VAE scaling_factor) so
    flow matching against N(0,1) noise sees a well-scaled target. decode()
    inverts the normalization, so the encode->decode roundtrip is exact.
    """

    _NUM_DOWN = 4  # 224 -> 14
    _STATS_MOMENTUM = 0.01
    # Freeze running stats after this many updates so the DiT's target latent
    # distribution becomes stationary (the encoder has long converged by then)
    _STATS_FREEZE_UPDATES = 2000

    def __init__(self, config: PredictorConfig):
        super().__init__()
        base = config.cnn_base_channels
        latent_channels = config.image_channels
        # "freeze" (legacy): stats stop updating after _STATS_FREEZE_UPDATES;
        # "ema": keep updating for the whole run (review 1.13)
        if config.cnn_stats_mode not in ("freeze", "ema"):
            raise ValueError(f"unknown cnn_stats_mode {config.cnn_stats_mode!r}")
        self._stats_mode = config.cnn_stats_mode

        self.register_buffer("latent_mean", torch.zeros(latent_channels))
        self.register_buffer("latent_std", torch.ones(latent_channels))
        self.register_buffer("latent_stats_initialized", torch.tensor(False))
        self.register_buffer("latent_stats_updates", torch.tensor(0, dtype=torch.long))

        channels = [base * (2**i) for i in range(self._NUM_DOWN)]  # 32, 64, 128, 256

        enc_layers = []
        in_ch = 3
        for out_ch in channels:
            enc_layers += [
                nn.Conv2d(in_ch, out_ch, kernel_size=3, stride=2, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.SiLU(),
            ]
            in_ch = out_ch
        enc_layers.append(nn.Conv2d(in_ch, latent_channels, kernel_size=1))
        self.encoder = nn.Sequential(*enc_layers)

        dec_layers = [nn.Conv2d(latent_channels, channels[-1], kernel_size=1)]
        in_ch = channels[-1]
        for out_ch in reversed(channels[:-1]):
            dec_layers += [
                nn.Upsample(scale_factor=2, mode="nearest"),
                nn.Conv2d(in_ch, out_ch, kernel_size=3, padding=1),
                nn.GroupNorm(8, out_ch),
                nn.SiLU(),
            ]
            in_ch = out_ch
        dec_layers += [
            nn.Upsample(scale_factor=2, mode="nearest"),
            nn.Conv2d(in_ch, 3, kernel_size=3, padding=1),
            nn.Tanh(),
        ]
        self.decoder = nn.Sequential(*dec_layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode images [B, T, H, W, C] in [-1, 1] to latents [B, T, N, C_lat]."""
        b, t, h, w, c = x.shape
        inputs = x.permute(0, 1, 4, 2, 3).reshape(b * t, c, h, w)

        latents = self.encoder(inputs)  # [B*T, C_lat, H', W']
        _, c_lat, h_lat, w_lat = latents.shape
        latents = latents.view(b, t, c_lat, h_lat * w_lat)
        latents = latents.permute(0, 1, 3, 2)  # B, T, N, C

        # Update running per-channel stats (training only; inference_mode in
        # predict_future disables grad, so eval/rollout never mutates buffers)
        if (
            self.training
            and torch.is_grad_enabled()
            and (self._stats_mode == "ema" or self.latent_stats_updates < self._STATS_FREEZE_UPDATES)
        ):
            with torch.no_grad():
                flat = latents.detach().float().reshape(-1, c_lat)
                batch_mean = flat.mean(dim=0)
                batch_std = flat.std(dim=0).clamp(min=1e-4)
                if self.latent_stats_initialized:
                    self.latent_mean.lerp_(batch_mean, self._STATS_MOMENTUM)
                    self.latent_std.lerp_(batch_std, self._STATS_MOMENTUM)
                else:
                    self.latent_mean.copy_(batch_mean)
                    self.latent_std.copy_(batch_std)
                    self.latent_stats_initialized.fill_(True)
                self.latent_stats_updates += 1

        latents = (latents - self.latent_mean) / self.latent_std

        return latents.to(x.dtype)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """Decode latents [B, T, N, C_lat] to images [B, T, H, W, C] in [-1, 1]."""
        z = (z * self.latent_std + self.latent_mean).to(z.dtype)
        b, t, n, c = z.shape
        h_lat = int(math.sqrt(n))
        if h_lat * h_lat != n:
            raise ValueError(
                f"Cannot reshape flattened spatial dim {n} to square. "
                f"Expected perfect square."
            )

        z = z.permute(0, 1, 3, 2).reshape(b * t, c, h_lat, h_lat)
        decoded = self.decoder(z)  # [B*T, 3, H, W]

        _, c_dec, h_dec, w_dec = decoded.shape
        decoded = decoded.reshape(b, t, c_dec, h_dec, w_dec)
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
            images=list(inputs), return_tensors="pt"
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
            out = self._encode_image(dummy)
            self._output_channels = out.shape[-1]  # 1024
            self._num_tokens = out.shape[1]

    def _encode_image(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """Florence2 image tokens: DaViT backbone, position embeddings, pooling, projection and norm.

        lerobot 0.4.3 vendored Florence2 and exposed this as `vlm._encode_image`. lerobot 0.7.1 uses
        the transformers `Florence2Model`, whose `get_image_features(...).pooler_output` is the same
        computation (its own XVLA policy made the same swap). The cast to the backbone dtype matches
        what the old `_encode_image` did first.
        """
        dtype = next(self._vlm.vision_tower.parameters()).dtype
        return self._vlm.get_image_features(pixel_values.to(dtype)).pooler_output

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
            emb = self._encode_image(inputs)  # [B*T, num_tokens, 1024]

        emb = emb.view(b, t, emb.shape[-2], emb.shape[-1])  # B, T, N, D
        return emb


class SmolVLAEncoder(nn.Module):
    def __init__(self, config: PredictorConfig):
        super().__init__()
        from transformers import SmolVLMForConditionalGeneration

        vlm = SmolVLMForConditionalGeneration.from_pretrained(
            config.vlm_model_name,
            dtype=torch.float32,  # transformers 5 renamed `torch_dtype` to `dtype`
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


class PI05Encoder(nn.Module):
    """Encoder that extracts SigLIP vision features from a PI05 checkpoint."""

    _IMAGE_SIZE = 224

    def __init__(self, config: PredictorConfig):
        super().__init__()
        from transformers.models.auto import CONFIG_MAPPING
        from transformers.models.paligemma.modeling_paligemma import (
            PaliGemmaForConditionalGeneration,
        )

        # Build PaliGemma config matching PI05's gemma_2b vision setup
        vlm_cfg = CONFIG_MAPPING["paligemma"]()
        vlm_cfg._vocab_size = 257152  # noqa: SLF001
        vlm_cfg.image_token_index = 257152
        vlm_cfg.text_config.hidden_size = 2048
        vlm_cfg.text_config.intermediate_size = 16384
        vlm_cfg.text_config.num_attention_heads = 8
        vlm_cfg.text_config.head_dim = 256
        vlm_cfg.text_config.num_hidden_layers = 18
        vlm_cfg.text_config.num_key_value_heads = 1
        vlm_cfg.text_config.hidden_activation = "gelu_pytorch_tanh"
        vlm_cfg.text_config.dtype = "float32"
        vlm_cfg.text_config.vocab_size = 257152
        vlm_cfg.vision_config.image_size = self._IMAGE_SIZE
        vlm_cfg.vision_config.intermediate_size = 4304
        vlm_cfg.vision_config.projection_dim = 2048
        vlm_cfg.vision_config.projector_hidden_act = "gelu_fast"
        vlm_cfg.vision_config.dtype = "float32"

        paligemma = PaliGemmaForConditionalGeneration(config=vlm_cfg)

        # Load vision weights from PI05 checkpoint
        if config.pi05_model_name:
            self._load_vision_weights(paligemma, config.pi05_model_name)

        # Keep only vision tower + multi-modal projector (transformers 5 dropped the top-level
        # `paligemma.vision_tower` shortcuts; the modules live under `paligemma.model`)
        self._vision_tower = paligemma.model.vision_tower
        self._multi_modal_projector = paligemma.model.multi_modal_projector
        del paligemma

        # Freeze
        self._vision_tower.eval()
        self._multi_modal_projector.eval()
        for p in self._vision_tower.parameters():
            p.requires_grad = False
        for p in self._multi_modal_projector.parameters():
            p.requires_grad = False

        # Determine output shape via dummy forward
        with torch.no_grad():
            dummy = torch.zeros(1, 3, self._IMAGE_SIZE, self._IMAGE_SIZE)
            vis_out = self._vision_tower(dummy).last_hidden_state
            proj_out = self._multi_modal_projector(vis_out)
            self._output_channels = proj_out.shape[-1]
            self._num_tokens = proj_out.shape[1]

    @staticmethod
    def _load_vision_weights(paligemma, model_name: str):
        from safetensors.torch import load_file
        from transformers.utils import cached_file

        try:
            resolved = cached_file(model_name, "model.safetensors")
        except Exception:
            print(f"[PI05Encoder] Could not resolve checkpoint for {model_name}, using random init")
            return

        full_state_dict = load_file(resolved)

        # Filter and remap: keep only paligemma vision keys
        # Checkpoint keys: model.paligemma_with_expert.paligemma.model.vision_tower.*
        # PaliGemma expects: model.vision_tower.* and model.multi_modal_projector.*
        # Checkpoints saved before transformers 5.6 nest the SigLIP tower one level deeper
        # (vision_tower.vision_model.*); 5.6 flattened it to vision_tower.* (the rename lerobot's
        # rename_legacy_vision_model_keys applies to its own policies).
        prefix = _PI05_VISION_KEY_PREFIX
        vision_sd = {}
        for key, value in full_state_dict.items():
            if key.startswith(prefix) and (
                "vision_tower" in key or "multi_modal_projector" in key
            ):
                new_key = "model." + key[len(prefix):].replace("vision_tower.vision_model.", "vision_tower.")
                vision_sd[new_key] = value

        missing, _ = paligemma.load_state_dict(vision_sd, strict=False)
        # Only the language model keys should be missing
        non_lang_missing = [k for k in missing if "language_model" not in k and "embed_tokens" not in k and "lm_head" not in k]
        if non_lang_missing:
            print(f"[PI05Encoder] Missing vision keys: {non_lang_missing[:10]}")
        print(f"[PI05Encoder] Loaded {len(vision_sd)} vision weights from {model_name}")

    @property
    def output_channels(self) -> int:
        return self._output_channels

    @property
    def num_tokens(self) -> int:
        return self._num_tokens

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode frames through PI05's SigLIP vision tower.

        Args:
            x: Images [B, T, H, W, C] in [-1, 1] float

        Returns:
            Features [B, T, num_tokens, output_channels]
        """
        b, t, h, w, c = x.shape
        inputs = x.permute(0, 1, 4, 2, 3)  # B, T, C, H, W
        inputs = inputs.reshape(b * t, c, h, w)

        # Resize to 224x224 expected by SigLIP
        if h != self._IMAGE_SIZE or w != self._IMAGE_SIZE:
            inputs = F.interpolate(
                inputs, size=(self._IMAGE_SIZE, self._IMAGE_SIZE),
                mode="bilinear", align_corners=False,
            )

        with torch.no_grad():
            vis_out = self._vision_tower(inputs).last_hidden_state
            emb = self._multi_modal_projector(vis_out)  # [B*T, N, D]

        emb = emb.view(b, t, emb.shape[-2], emb.shape[-1])  # B, T, N, D
        return emb
