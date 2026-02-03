# from typing import Tuple, Optional
# import math
#
# import torch
# import torch.nn as nn
# import torch.nn.functional as F
# from torch.utils.checkpoint import checkpoint
#
#
# # -----------------------------------------------------------------------------
# # Utilities
# # -----------------------------------------------------------------------------
#
#
# def sinusoidal_embedding(
#         t: torch.Tensor, dim: int, max_period: float = 10_000.0
# ) -> torch.Tensor:
#     """Generate sinusoidal embeddings for timesteps."""
#     half = dim // 2
#     freqs = torch.exp(
#         -math.log(max_period) * torch.arange(half, dtype=torch.float32, device=t.device) / half
#     )
#     args = t[:, None].float() * freqs[None, :]
#     emb = torch.cat([torch.cos(args), torch.sin(args)], dim=-1)
#     if dim % 2 == 1:
#         emb = F.pad(emb, (0, 1))
#     return emb
#
#
# def get_2d_sincos_pos_embed(embed_dim: int, grid: Tuple[int, int], device: torch.device) -> torch.Tensor:
#     """Generate 2D sinusoidal positional embeddings."""
#     t, n = grid
#
#     def _pe(d: int, pos: torch.Tensor) -> torch.Tensor:
#         assert d % 2 == 0
#         omega = torch.arange(d // 2, dtype=torch.float32, device=device)
#         omega = 1.0 / (10_000 ** (omega / (d / 2)))
#         out = torch.einsum("m,d->md", pos.reshape(-1), omega)
#         return torch.cat([torch.sin(out), torch.cos(out)], dim=-1)
#
#     d_half = embed_dim // 2
#     d_other = embed_dim - d_half
#     pos_t = torch.arange(t, dtype=torch.float32, device=device)
#     pos_n = torch.arange(n, dtype=torch.float32, device=device)
#     emb_t = _pe(d_half, pos_t)  # [t, d/2]
#     emb_n = _pe(d_other, pos_n)  # [n, d/2 or d/2+1]
#     emb_t = emb_t[:, None, :].repeat(1, n, 1)
#     emb_n = emb_n[None, :, :].repeat(t, 1, 1)
#     emb = torch.cat([emb_t, emb_n], dim=-1)  # [t, n, C]
#     return emb.reshape(1, t, n, embed_dim)
#
#
# def make_block_causal_mask_with_spatial(
#         T: int, N: int, num_history: int, device: torch.device
# ) -> torch.Tensor:
#     """
#     Creates a mask for Cross-Attention with explicit spatial dimension handling.
#
#     Args:
#         T: Number of future timesteps
#         N: Number of spatial tokens per timestep
#         num_history: Number of history tokens
#         device: Device to create tensor on
#
#     Returns:
#         mask: Boolean tensor shape (1, 1, T*N, num_history + T)
#     """
#     # Query time indices: each spatial token in a time block gets the same time index
#     query_time_idx = torch.arange(T, device=device).repeat_interleave(N)
#
#     # History tokens are always visible (False = not masked): (T*N, num_history)
#     history_mask = torch.zeros((T * N, num_history), dtype=torch.bool, device=device)
#
#     # Action tokens are causally masked (True = masked out): (T*N, T)
#     key_action_time_idx = torch.arange(T, device=device)
#     action_mask = query_time_idx[:, None] < key_action_time_idx[None, :]
#
#     # Concatenate: [history | actions]
#     full_mask = torch.cat([history_mask, action_mask], dim=1)
#
#     return full_mask[None, None, :, :]
#
#
# def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
#     """
#     AdaLN modulation: x * (1 + scale) + shift.
#
#     Args:
#         x: Input tensor of shape (Batch, Seq, Dim)
#         shift: Shift tensor of shape (Batch, Dim)
#         scale: Scale tensor of shape (Batch, Dim)
#
#     Returns:
#         Modulated tensor of shape (Batch, Seq, Dim)
#     """
#     return x * (1.0 + scale[:, None, :]) + shift[:, None, :]
#
#
# # -----------------------------------------------------------------------------
# # Core Blocks
# # -----------------------------------------------------------------------------
#
#
# class MLP(nn.Module):
#     def __init__(self, in_dim: int, hidden: int, out_dim: int):
#         super().__init__()
#         self.fc1 = nn.Linear(in_dim, hidden)
#         self.fc2 = nn.Linear(hidden, out_dim)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.fc2(F.silu(self.fc1(x)))
#
#
# # -----------------------------------------------------------------------------
# # Embedders
# # -----------------------------------------------------------------------------
#
#
# class TimestepEmbedder(nn.Module):
#     def __init__(self, hidden_size: int, freq_dim: int = 256):
#         super().__init__()
#         self.fc1 = nn.Linear(freq_dim, hidden_size)
#         self.fc2 = nn.Linear(hidden_size, hidden_size)
#         self.freq_dim = freq_dim
#
#     def forward(self, t_scalar: torch.Tensor) -> torch.Tensor:
#         t_emb = sinusoidal_embedding(t_scalar, self.freq_dim)
#         return self.fc2(F.silu(self.fc1(t_emb)))
#
#
# # -----------------------------------------------------------------------------
# # Simple Video Transformer (temporal encoder with a global token)
# # -----------------------------------------------------------------------------
#
#
# class TransformerBlock(nn.Module):
#     def __init__(
#             self,
#             dim: int,
#             num_heads: int,
#             mlp_ratio: float = 2.0,
#             dropout: float = 0.0,
#     ):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(dim, eps=1e-6)
#         self.attn = nn.MultiheadAttention(
#             embed_dim=dim,
#             num_heads=num_heads,
#             dropout=dropout,
#             batch_first=True,
#         )
#         self.norm2 = nn.LayerNorm(dim, eps=1e-6)
#         self.ffn = MLP(dim, int(dim * mlp_ratio), dim)
#         self.drop = nn.Dropout(dropout) if dropout > 0 else None
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         # Self-attention
#         h = self.norm1(x)
#         h, _ = self.attn(h, h, h, need_weights=False)
#         if self.drop is not None:
#             h = self.drop(h)
#         x = x + h
#
#         # FFN
#         h2 = self.ffn(self.norm2(x))
#         if self.drop is not None:
#             h2 = self.drop(h2)
#         return x + h2
#
#
# class MultiViewVideoTransformer(nn.Module):
#     """Video Transformer that handles multiple camera views with cross-attention."""
#
#     def __init__(
#             self,
#             in_channel: int,
#             dim: int,
#             depth: int = 8,
#             num_heads: int = 8,
#             num_cross_attn_layers: int = 2,
#     ):
#         super().__init__()
#         self.token = nn.Parameter(torch.zeros(1, 1, dim))
#         self.inp = nn.Linear(in_channel, dim)
#
#         # Learnable view embeddings
#         self.max_views = 4
#         self.view_embeddings = nn.Parameter(torch.zeros(self.max_views, 1, dim))
#
#         # Self-attention blocks (within each view)
#         self.blocks = nn.ModuleList([
#             TransformerBlock(dim, num_heads, mlp_ratio=2.0, dropout=0.0)
#             for _ in range(depth)
#         ])
#
#         # Cross-attention blocks (across views)
#         self.cross_view_layers = nn.ModuleList([
#             CrossViewAttentionBlock(dim, num_heads)
#             for _ in range(num_cross_attn_layers)
#         ])
#
#         self.dim = dim
#
#     def forward(self, views: list[torch.Tensor]) -> torch.Tensor:
#         """
#         Process multiple views and return fused history features.
#
#         Args:
#             views: List of tensors, each of shape [B, T, N, Cin]
#
#         Returns:
#             Fused features of shape [B, N, C] for the primary view
#         """
#         num_views = len(views)
#         if num_views == 0:
#             raise ValueError("At least one view must be provided")
#
#         B, T, N, Cin = views[0].shape
#
#         # Process each view through input projection
#         view_features = []
#         for v_idx, view in enumerate(views):
#             x = self.inp(view)  # [B, T, N, C]
#
#             # Add view-specific embedding
#             view_emb = self.view_embeddings[v_idx]  # [1, C]
#             x = x + view_emb[None, None, :, :]  # Broadcast to [B, T, N, C]
#
#             # Reshape for temporal processing: [B*N, T, C]
#             x = x.reshape(B * N, T, -1)
#
#             # Add CLS token
#             cls = self.token.expand(B * N, 1, self.dim)
#             x = torch.cat([cls, x], dim=1)  # [B*N, T+1, C]
#
#             # Self-attention within this view
#             for block in self.blocks:
#                 x = block(x)
#
#             # Extract CLS token as view summary: [B*N, C] -> [B, N, C]
#             view_summary = x[:, 0, :].reshape(B, N, -1)
#             view_features.append(view_summary)
#
#         # If only one view, return directly
#         if num_views == 1:
#             return view_features[0]
#
#         # Stack views for cross-attention: [B, num_views, N, C]
#         stacked = torch.stack(view_features, dim=1)
#
#         # Apply cross-view attention
#         for cross_layer in self.cross_view_layers:
#             stacked = cross_layer(stacked)
#
#         # Return primary view features (first view, enriched with cross-view info)
#         return stacked[:, 0, :, :]  # [B, N, C]
#
#
# class CrossViewAttentionBlock(nn.Module):
#     """Cross-attention block that allows views to attend to each other."""
#
#     def __init__(self, dim: int, num_heads: int, mlp_ratio: float = 2.0):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(dim, eps=1e-6)
#         self.cross_attn = nn.MultiheadAttention(
#             embed_dim=dim,
#             num_heads=num_heads,
#             batch_first=True,
#         )
#         self.norm2 = nn.LayerNorm(dim, eps=1e-6)
#         self.ffn = MLP(dim, int(dim * mlp_ratio), dim)
#
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         """
#         Args:
#             x: [B, num_views, N, C]
#         Returns:
#             [B, num_views, N, C]
#         """
#         B, V, N, C = x.shape
#
#         # Reshape to process each spatial position across all views
#         # [B, V, N, C] -> [B*N, V, C]
#         x_flat = x.permute(0, 2, 1, 3).reshape(B * N, V, C)
#
#         # Cross-attention: each view attends to all views
#         x_norm = self.norm1(x_flat)
#         attn_out, _ = self.cross_attn(x_norm, x_norm, x_norm, need_weights=False)
#         x_flat = x_flat + attn_out
#
#         # FFN
#         x_flat = x_flat + self.ffn(self.norm2(x_flat))
#
#         # Reshape back: [B*N, V, C] -> [B, V, N, C]
#         return x_flat.reshape(B, N, V, C).permute(0, 2, 1, 3)
#
#
# class CrossAttention(nn.Module):
#     def __init__(self, dim: int, num_heads: int):
#         super().__init__()
#         self.attn = nn.MultiheadAttention(
#             embed_dim=dim,
#             num_heads=num_heads,
#             batch_first=True,
#         )
#
#     def forward(
#             self,
#             x_q: torch.Tensor,
#             x_kv: torch.Tensor,
#             mask: Optional[torch.Tensor] = None,
#     ) -> torch.Tensor:
#         attn_mask = None
#         if mask is not None:
#             attn_mask = mask.squeeze(0).squeeze(0)  # Remove batch and head dims
#
#         output, _ = self.attn(x_q, x_kv, x_kv, attn_mask=attn_mask, need_weights=False)
#         return output
#
#
# class AdaLNModulator(nn.Module):
#     def __init__(self, dim: int):
#         super().__init__()
#         self.fc1 = nn.Linear(dim, dim)
#         self.fc2 = nn.Linear(dim, 6 * dim)
#         # Initialize fc2 weights to zero
#         nn.init.zeros_(self.fc2.weight)
#         nn.init.zeros_(self.fc2.bias)
#
#     def forward(self, t: torch.Tensor):
#         h = F.silu(self.fc1(t))
#         h = self.fc2(h)
#         return torch.chunk(h, 6, dim=-1)
#
#
# class DiTBlock(nn.Module):
#     def __init__(self, hidden_size: int, num_heads: int):
#         super().__init__()
#         self.norm1 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.norm2 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.norm3 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.norm4 = nn.LayerNorm(hidden_size, eps=1e-6)
#         self.attn = CrossAttention(hidden_size, num_heads)
#         self.cross1 = CrossAttention(hidden_size, num_heads)
#         self.cross2 = CrossAttention(hidden_size, num_heads)
#         self.mlp1 = MLP(hidden_size, int(hidden_size * 4.0), hidden_size)
#         self.mlp2 = MLP(hidden_size, int(hidden_size * 4.0), hidden_size)
#         self.mod1 = AdaLNModulator(hidden_size)
#         self.mod2 = AdaLNModulator(hidden_size)
#
#     def forward(
#             self,
#             x_image: torch.Tensor,
#             x_video: torch.Tensor,
#             t_embedding: torch.Tensor,
#             history: torch.Tensor,
#             block_type: str,
#             state: Optional[torch.Tensor] = None,
#             actions: Optional[torch.Tensor] = None,
#             context_mask: Optional[torch.Tensor] = None,
#     ) -> tuple[torch.Tensor, torch.Tensor]:
#         assert(block_type in ["spatial", "temporal"])
#         assert(x_image.shape == x_video.shape)
#
#         b, t, c, n = x_image.shape
#
#         if state is not None:
#             context = torch.cat([state, history], dim=1)
#         else:
#             context = history
#
#         x_image = x_image.reshape(b, t * c, n)
#         x_image = x_image + self.cross1(x_image, context, mask=context_mask)
#         x_image = x_image.reshape(b, t, c, n)
#
#         x_video = x_video.reshape(b, t * c, n)
#         x_video = x_video + self.cross2(x_video, context, mask=context_mask)
#         x_video = x_video.reshape(b, t, c, n)
#
#         # 2. Factorized Self-Attention (Spatial or Temporal)
#         if block_type == "spatial":
#             # Spatial: [B, T, C, N] -> [B*T, C, N]
#             x_image_bt = x_image.reshape(b * t, c, n)
#             x_video_bt = x_video.reshape(b * t, c, n)
#
#             # Conditioning: [B, N] -> [B*T, N]
#             t_bt = t_embedding.repeat_interleave(t, dim=0)
#             if actions is not None:
#                 # actions: [B, T, N] -> [B*T, N]
#                 t_bt = t_bt + actions.reshape(b * t, n)
#
#             s_msa_i, sc_msa_i, g_msa_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod1(t_bt)
#             s_msa_v, sc_msa_v, g_msa_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod2(t_bt)
#
#             x_i_tmp = modulate(self.norm1(x_image_bt), s_msa_i, sc_msa_i)
#             x_v_tmp = modulate(self.norm2(x_video_bt), s_msa_v, sc_msa_v)
#             x_tmp = torch.cat([x_i_tmp, x_v_tmp], dim=1)
#             y = self.attn(x_tmp, x_tmp)
#
#             x_image_bt = x_image_bt + (1.0 + g_msa_i[:, None, :]) * y[:, :c, :]
#             x_image_bt = x_image_bt + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
#                 modulate(self.norm3(x_image_bt), s_mlp_i, sc_mlp_i)
#             )
#             x_video_bt = x_video_bt + (1.0 + g_msa_v[:, None, :]) * y[:, c:, :]
#             x_video_bt = x_video_bt + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
#                 modulate(self.norm4(x_video_bt), s_mlp_v, sc_mlp_v)
#             )
#
#             x_image = x_image_bt.reshape(b, t, c, n)
#             x_video = x_video_bt.reshape(b, t, c, n)
#
#         else:  # temporal
#             # Temporal: [B, T, C, N] -> [B*C, T, N] (attend across time for each spatial token)
#             x_image_bc = x_image.permute(0, 2, 1, 3).reshape(b * c, t, n)
#             x_video_bc = x_video.permute(0, 2, 1, 3).reshape(b * c, t, n)
#
#             # Conditioning: [B, N] -> [B*C, N] (broadcast timestep embedding to each spatial token)
#             t_bc = t_embedding.repeat_interleave(c, dim=0)
#             if actions is not None:
#                 # actions: [B, T, N] -> expand to [B, C, T, N] -> [B*C, T, N] -> mean over T -> [B*C, N]
#                 # actions_bc = actions[:, None, :, :].expand(b, c, t, n).reshape(b * c, t, n).mean(dim=1)
#                 actions_bc = actions[:, None, :, :].expand(b, c, t, n).reshape(b * c, t, n)
#                 t_bc = t_bc + actions_bc
#
#             s_msa_i, sc_msa_i, g_msa_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod1(t_bc)
#             s_msa_v, sc_msa_v, g_msa_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod2(t_bc)
#
#             x_i_tmp = modulate(self.norm1(x_image_bc), s_msa_i, sc_msa_i)
#             x_v_tmp = modulate(self.norm2(x_video_bc), s_msa_v, sc_msa_v)
#             x_tmp = torch.cat([x_i_tmp, x_v_tmp], dim=1)
#             y = self.attn(x_tmp, x_tmp)
#
#             x_image_bc = x_image_bc + (1.0 + g_msa_i[:, None, :]) * y[:, :t, :]
#             x_image_bc = x_image_bc + (1.0 + g_mlp_i[:, None, :]) * self.mlp1(
#                 modulate(self.norm3(x_image_bc), s_mlp_i, sc_mlp_i)
#             )
#             x_video_bc = x_video_bc + (1.0 + g_msa_v[:, None, :]) * y[:, t:, :]
#             x_video_bc = x_video_bc + (1.0 + g_mlp_v[:, None, :]) * self.mlp2(
#                 modulate(self.norm4(x_video_bc), s_mlp_v, sc_mlp_v)
#             )
#
#             # Reshape back: [B*C, T, N] -> [B, C, T, N] -> [B, T, C, N]
#             x_image = x_image_bc.reshape(b, c, t, n).permute(0, 2, 1, 3)
#             x_video = x_video_bc.reshape(b, c, t, n).permute(0, 2, 1, 3)
#
#         return x_image, x_video
#
#
# # -----------------------------------------------------------------------------
# # Main Diffusion Transformer
# # -----------------------------------------------------------------------------
#
# class DiffusionTransformer(nn.Module):
#     """DiT that can handle optional action conditioning.
#
#     Args:
#         in_channel: Number of input channels
#         hidden_size: Hidden dimension for transformer
#         num_heads: Number of attention heads
#         n_layers: Number of transformer blocks
#     """
#
#     def __init__(
#             self,
#             in_channel: int,
#             hidden_size: int,
#             num_heads: int,
#             n_layers: int,
#     ):
#         super().__init__()
#         self.hidden_size = hidden_size
#
#         self.time_encoder = TimestepEmbedder(hidden_size)
#         self.image_encoder = nn.Linear(in_channel, hidden_size)
#         self.video_encoder = nn.Linear(hidden_size, hidden_size)
#
#         self.blocks = nn.ModuleList([
#             DiTBlock(hidden_size, num_heads)
#             for _ in range(n_layers)
#         ])
#
#         # Transformer for fusing image and video history
#         self.history_fusion_transformer = nn.ModuleList([
#             TransformerBlock(hidden_size, num_heads, mlp_ratio=2.0)
#             for _ in range(2)
#         ])
#
#         self.final_image_norm = nn.LayerNorm(hidden_size)
#         self.final_image_linear = nn.Linear(hidden_size, in_channel)
#         self.final_video_norm = nn.LayerNorm(hidden_size)
#         self.final_video_linear = nn.Linear(hidden_size, hidden_size)
#         nn.init.zeros_(self.final_image_linear.weight)
#         nn.init.zeros_(self.final_image_linear.bias)
#         nn.init.zeros_(self.final_video_linear.weight)
#         nn.init.zeros_(self.final_video_linear.bias)
#
#     def forward(
#             self,
#             x_image_noisy: torch.Tensor,
#             x_video_noisy: torch.Tensor,
#             image_history: torch.Tensor,
#             video_history: torch.Tensor,
#             timestep: torch.Tensor,
#             action_tokens: Optional[torch.Tensor] = None,
#             state_tokens: Optional[torch.Tensor] = None,
#     ) -> tuple[torch.Tensor, torch.Tensor]:
#         x_image = self.image_encoder(x_image_noisy)
#         x_video = self.video_encoder(x_video_noisy)
#
#         # Add positional embeddings
#         b, t, n, c = x_image.shape
#         pos = get_2d_sincos_pos_embed(self.hidden_size, (t, n), x_image.device)
#         x_image = x_image + pos
#         x_video = x_video + pos
#
#         t_embedding = self.time_encoder(torch.log(timestep + 1e-8))
#
#         image_history_features = self.image_encoder(image_history)
#         video_history_features = self.video_encoder(video_history)
#
#         # Flatten temporal and spatial dimensions
#         b, t, n, c = image_history_features.shape
#         img_hist_flat = image_history_features.reshape(b, t * n, c)
#         vid_hist_flat = video_history_features.reshape(b, t * n, c)
#
#         # Concatenate and fuse with transformer (with gradient checkpointing)
#         history_features = torch.cat([img_hist_flat, vid_hist_flat], dim=1)
#         for fusion_block in self.history_fusion_transformer:
#             if self.training:
#                 history_features = checkpoint(fusion_block, history_features, use_reentrant=False)
#             else:
#                 history_features = fusion_block(history_features)
#
#         context_mask = None
#
#         # Transformer blocks with gradient checkpointing
#         for i, block in enumerate(self.blocks):
#             mode = "spatial" if i % 2 == 0 else "temporal"
#
#             def create_block_forward(block, mode):
#                 def block_forward(x_img, x_vid, t_emb, hist, state, actions, ctx_mask):
#                     return block(
#                         x_image=x_img,
#                         x_video=x_vid,
#                         t_embedding=t_emb,
#                         history=hist,
#                         state=state,
#                         actions=actions,
#                         block_type=mode,
#                         context_mask=ctx_mask,
#                     )
#                 return block_forward
#
#             if self.training:
#                 x_image, x_video = checkpoint(
#                     create_block_forward(block, mode),
#                     x_image, x_video, t_embedding, history_features,
#                     state_tokens, action_tokens, context_mask,
#                     use_reentrant=False,
#                 )
#             else:
#                 x_image, x_video = block(
#                     x_image=x_image,
#                     x_video=x_video,
#                     t_embedding=t_embedding,
#                     history=history_features,
#                     state=state_tokens,
#                     actions=action_tokens,
#                     block_type=mode,
#                     context_mask=context_mask,
#                 )
#
#         x_image = self.final_image_norm(x_image)
#         x_image = self.final_image_linear(x_image)
#         x_video = self.final_video_norm(x_video)
#         x_video = self.final_video_linear(x_video)
#         return x_image, x_video

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint
from typing import Optional
import math


# =============================================================================
# Core Building Blocks
# =============================================================================

def modulate(x: torch.Tensor, shift: torch.Tensor, scale: torch.Tensor) -> torch.Tensor:
    """Apply AdaLN modulation: scale * x + shift"""
    return x * (1.0 + scale[:, None, :]) + shift[:, None, :]


def get_2d_sincos_pos_embed(
        embed_dim: int,
        grid_size: tuple[int, int],
        device: torch.device,
) -> torch.Tensor:
    """Generate 2D sinusoidal positional embeddings."""
    t, n = grid_size

    # Temporal positions
    t_pos = torch.arange(t, device=device).float()
    # Spatial positions
    n_pos = torch.arange(n, device=device).float()

    # Split embedding dim between temporal and spatial
    half_dim = embed_dim // 2

    # Temporal embedding
    t_embed = get_1d_sincos_embed(t_pos, half_dim, device)  # [T, half_dim]
    # Spatial embedding
    n_embed = get_1d_sincos_embed(n_pos, half_dim, device)  # [N, half_dim]

    # Combine: [T, N, embed_dim]
    t_embed = t_embed[:, None, :].expand(t, n, half_dim)
    n_embed = n_embed[None, :, :].expand(t, n, half_dim)

    pos_embed = torch.cat([t_embed, n_embed], dim=-1)
    return pos_embed


def get_1d_sincos_embed(
        positions: torch.Tensor,
        embed_dim: int,
        device: torch.device,
) -> torch.Tensor:
    """Generate 1D sinusoidal positional embeddings."""
    half_dim = embed_dim // 2
    freqs = torch.exp(
        -math.log(10000.0) * torch.arange(half_dim, device=device) / half_dim
    )
    args = positions[:, None] * freqs[None, :]
    return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class TimestepEmbedder(nn.Module):
    """Embeds scalar diffusion timesteps into vectors."""

    def __init__(self, hidden_size: int, frequency_dim: int = 256):
        super().__init__()
        self.mlp = nn.Sequential(
            nn.Linear(frequency_dim, hidden_size),
            nn.SiLU(),
            nn.Linear(hidden_size, hidden_size),
        )
        self.frequency_dim = frequency_dim

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        # t: [B] or [B, 1]
        if t.dim() == 1:
            t = t[:, None]

        half_dim = self.frequency_dim // 2
        freqs = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, device=t.device) / half_dim
        )
        args = t * freqs[None, :]
        embed = torch.cat([torch.sin(args), torch.cos(args)], dim=-1)
        return self.mlp(embed)


class AdaLNModulator(nn.Module):
    """
    Adaptive LayerNorm modulation.
    Outputs shift, scale, and gate for both attention and MLP.
    """

    def __init__(self, hidden_size: int):
        super().__init__()
        self.linear = nn.Linear(hidden_size, 6 * hidden_size)
        self._init_weights()

    def _init_weights(self):
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, conditioning: torch.Tensor) -> tuple[torch.Tensor, ...]:
        out = self.linear(conditioning)
        return out.chunk(6, dim=-1)


class MLP(nn.Module):
    """Standard MLP with GELU activation."""

    def __init__(
            self,
            in_features: int,
            hidden_features: int,
            out_features: int,
            dropout: float = 0.0,
    ):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.fc1(x)
        x = self.act(x)
        x = self.dropout(x)
        x = self.fc2(x)
        x = self.dropout(x)
        return x


class CrossAttention(nn.Module):
    """Cross-attention with optional mask."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = hidden_size // num_heads
        self.scale = self.head_dim ** -0.5

        self.q_proj = nn.Linear(hidden_size, hidden_size)
        self.k_proj = nn.Linear(hidden_size, hidden_size)
        self.v_proj = nn.Linear(hidden_size, hidden_size)
        self.out_proj = nn.Linear(hidden_size, hidden_size)
        self.dropout = nn.Dropout(dropout)

    def forward(
            self,
            q: torch.Tensor,
            kv: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            attn_bias: Optional[torch.Tensor] = None,
            return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        b, n, d = q.shape
        _, s, _ = kv.shape

        q = self.q_proj(q).reshape(b, n, self.num_heads, self.head_dim).transpose(1, 2)
        k = self.k_proj(kv).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)
        v = self.v_proj(kv).reshape(b, s, self.num_heads, self.head_dim).transpose(1, 2)

        attn = (q @ k.transpose(-2, -1)) * self.scale

        if attn_bias is not None:
            attn = attn + attn_bias

        if mask is not None:
            attn = attn.masked_fill(mask == 0, float('-inf'))

        attn = attn.softmax(dim=-1)
        attn = self.dropout(attn)

        out = (attn @ v).transpose(1, 2).reshape(b, n, d)
        out = self.out_proj(out)

        if return_attn:
            return out, attn
        return out


class SelfAttention(nn.Module):
    """Self-attention wrapper."""

    def __init__(self, hidden_size: int, num_heads: int, dropout: float = 0.0):
        super().__init__()
        self.attn = CrossAttention(hidden_size, num_heads, dropout)

    def forward(
            self,
            x: torch.Tensor,
            mask: Optional[torch.Tensor] = None,
            attn_bias: Optional[torch.Tensor] = None,
            return_attn: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return self.attn(x, x, mask=mask, attn_bias=attn_bias, return_attn=return_attn)


class TransformerBlock(nn.Module):
    """Standard transformer block for history fusion."""

    def __init__(self, hidden_size: int, num_heads: int, mlp_ratio: float = 4.0):
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_size)
        self.attn = SelfAttention(hidden_size, num_heads)
        self.norm2 = nn.LayerNorm(hidden_size)
        self.mlp = MLP(hidden_size, int(hidden_size * mlp_ratio), hidden_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.norm1(x))
        x = x + self.mlp(self.norm2(x))
        return x


# =============================================================================
# DiT Block (Improved Version)
# =============================================================================

class DiTBlock(nn.Module):
    """
    Diffusion Transformer block for joint image-video processing.

    Features:
    - Separate self-attention per stream (image/video)
    - Explicit cross-attention between streams
    - AdaLN modulation on all attention operations
    - Proper per-timestep action conditioning for temporal attention
    """

    def __init__(
            self,
            hidden_size: int,
            num_heads: int,
            dropout: float = 0.0,
            cross_modal_attention: bool = True,
            use_action_bias: bool = True,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.num_heads = num_heads
        self.cross_modal_attention = cross_modal_attention
        self.use_action_bias = use_action_bias

        # Layer norms
        self.norm_img_attn = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_vid_attn = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_img_cross = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_vid_cross = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_img_mlp = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_vid_mlp = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_img_context = nn.LayerNorm(hidden_size, eps=1e-6)
        self.norm_vid_context = nn.LayerNorm(hidden_size, eps=1e-6)

        # Self-attention (separate per stream)
        self.self_attn_img = SelfAttention(hidden_size, num_heads, dropout)
        self.self_attn_vid = SelfAttention(hidden_size, num_heads, dropout)

        # Cross-attention between streams
        if cross_modal_attention:
            self.cross_attn_img_to_vid = CrossAttention(hidden_size, num_heads, dropout)
            self.cross_attn_vid_to_img = CrossAttention(hidden_size, num_heads, dropout)
            self.mod_img_cross = AdaLNModulator(hidden_size)
            self.mod_vid_cross = AdaLNModulator(hidden_size)

        # Context cross-attention
        self.context_attn_img = CrossAttention(hidden_size, num_heads, dropout)
        self.context_attn_vid = CrossAttention(hidden_size, num_heads, dropout)

        # MLPs
        mlp_hidden = int(hidden_size * 4.0)
        self.mlp_img = MLP(hidden_size, mlp_hidden, hidden_size, dropout)
        self.mlp_vid = MLP(hidden_size, mlp_hidden, hidden_size, dropout)

        # AdaLN modulators
        self.mod_img = AdaLNModulator(hidden_size)
        self.mod_vid = AdaLNModulator(hidden_size)
        self.mod_img_context = AdaLNModulator(hidden_size)
        self.mod_vid_context = AdaLNModulator(hidden_size)

        # Action bias projection for temporal attention
        if use_action_bias:
            self.action_to_bias = nn.Sequential(
                nn.Linear(hidden_size, hidden_size),
                nn.GELU(),
                nn.Linear(hidden_size, num_heads),
            )
            nn.init.zeros_(self.action_to_bias[-1].weight)
            nn.init.zeros_(self.action_to_bias[-1].bias)

    def _get_conditioning(
            self,
            t_embedding: torch.Tensor,
            actions: Optional[torch.Tensor],
            block_type: str,
            b: int, t: int, c: int, n: int,
    ) -> tuple[torch.Tensor, Optional[torch.Tensor]]:
        """Prepare conditioning tensors."""
        if block_type == "spatial":
            cond = t_embedding.repeat_interleave(t, dim=0)
            actions_seq = None
            if actions is not None:
                cond = cond + actions.reshape(b * t, n)
        else:
            cond = t_embedding.repeat_interleave(c, dim=0)
            actions_seq = None
            if actions is not None:
                actions_seq = actions[:, None, :, :].expand(b, c, t, n).reshape(b * c, t, n)
                cond = cond + actions_seq.mean(dim=1)
        return cond, actions_seq

    def _compute_action_attention_bias(
            self,
            actions_seq: torch.Tensor,
            seq_len: int,
    ) -> torch.Tensor:
        """Compute attention bias from per-timestep actions for temporal attention."""
        # actions_seq: [B*C, T, N] -> [B*C, T, num_heads]
        action_bias = self.action_to_bias(actions_seq)
        # [B*C, T, num_heads] -> [B*C, num_heads, 1, T] -> [B*C, num_heads, T, T]
        bias = action_bias.permute(0, 2, 1).unsqueeze(2)
        return bias.expand(-1, -1, seq_len, -1)

    def _reshape_for_attention(
            self,
            x_image: torch.Tensor,
            x_video: torch.Tensor,
            block_type: str,
    ) -> tuple[torch.Tensor, torch.Tensor, tuple]:
        b, t, c, n = x_image.shape
        if block_type == "spatial":
            x_image = x_image.reshape(b * t, c, n)
            x_video = x_video.reshape(b * t, c, n)
            shape_info = (b, t, c, n, "spatial")
        else:
            x_image = x_image.permute(0, 2, 1, 3).reshape(b * c, t, n)
            x_video = x_video.permute(0, 2, 1, 3).reshape(b * c, t, n)
            shape_info = (b, t, c, n, "temporal")
        return x_image, x_video, shape_info

    def _restore_shape(
            self,
            x_image: torch.Tensor,
            x_video: torch.Tensor,
            shape_info: tuple,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        b, t, c, n, block_type = shape_info
        if block_type == "spatial":
            x_image = x_image.reshape(b, t, c, n)
            x_video = x_video.reshape(b, t, c, n)
        else:
            x_image = x_image.reshape(b, c, t, n).permute(0, 2, 1, 3)
            x_video = x_video.reshape(b, c, t, n).permute(0, 2, 1, 3)
        return x_image, x_video

    def _apply_context_attention(
            self,
            x_img: torch.Tensor,
            x_vid: torch.Tensor,
            context: torch.Tensor,
            t_embedding: torch.Tensor,
            context_mask: Optional[torch.Tensor],
            b: int, t: int, c: int, n: int,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply modulated context cross-attention."""
        s_ctx_i, sc_ctx_i, g_ctx_i, _, _, _ = self.mod_img_context(t_embedding)
        s_ctx_v, sc_ctx_v, g_ctx_v, _, _, _ = self.mod_vid_context(t_embedding)

        x_img_flat = x_img.reshape(b, t * c, n)
        x_vid_flat = x_vid.reshape(b, t * c, n)

        x_img_normed = self.norm_img_context(x_img_flat)
        x_vid_normed = self.norm_vid_context(x_vid_flat)

        x_img_normed = x_img_normed * (1.0 + sc_ctx_i[:, None, :]) + s_ctx_i[:, None, :]
        x_vid_normed = x_vid_normed * (1.0 + sc_ctx_v[:, None, :]) + s_ctx_v[:, None, :]

        y_img = self.context_attn_img(x_img_normed, context, mask=context_mask)
        y_vid = self.context_attn_vid(x_vid_normed, context, mask=context_mask)

        x_img_flat = x_img_flat + (1.0 + g_ctx_i[:, None, :]) * y_img
        x_vid_flat = x_vid_flat + (1.0 + g_ctx_v[:, None, :]) * y_vid

        return x_img_flat.reshape(b, t, c, n), x_vid_flat.reshape(b, t, c, n)

    def _apply_self_attention(
            self,
            x_img: torch.Tensor,
            x_vid: torch.Tensor,
            cond: torch.Tensor,
            attn_bias: Optional[torch.Tensor] = None,
            return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[dict], tuple, tuple]:
        """Apply self-attention with AdaLN modulation."""
        s_attn_i, sc_attn_i, g_attn_i, s_mlp_i, sc_mlp_i, g_mlp_i = self.mod_img(cond)
        s_attn_v, sc_attn_v, g_attn_v, s_mlp_v, sc_mlp_v, g_mlp_v = self.mod_vid(cond)

        x_img_normed = modulate(self.norm_img_attn(x_img), s_attn_i, sc_attn_i)
        x_vid_normed = modulate(self.norm_vid_attn(x_vid), s_attn_v, sc_attn_v)

        attn_info = None
        if return_attn:
            y_img, attn_img = self.self_attn_img(x_img_normed, attn_bias=attn_bias, return_attn=True)
            y_vid, attn_vid = self.self_attn_vid(x_vid_normed, attn_bias=attn_bias, return_attn=True)
            attn_info = {'self_attn_img': attn_img, 'self_attn_vid': attn_vid}
        else:
            y_img = self.self_attn_img(x_img_normed, attn_bias=attn_bias)
            y_vid = self.self_attn_vid(x_vid_normed, attn_bias=attn_bias)

        x_img = x_img + (1.0 + g_attn_i[:, None, :]) * y_img
        x_vid = x_vid + (1.0 + g_attn_v[:, None, :]) * y_vid

        return x_img, x_vid, attn_info, (s_mlp_i, sc_mlp_i, g_mlp_i), (s_mlp_v, sc_mlp_v, g_mlp_v)

    def _apply_cross_modal_attention(
            self,
            x_img: torch.Tensor,
            x_vid: torch.Tensor,
            cond: torch.Tensor,
            return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor, Optional[dict]]:
        """Apply cross-attention between streams."""
        if not self.cross_modal_attention:
            return x_img, x_vid, None

        s_cross_i, sc_cross_i, g_cross_i, _, _, _ = self.mod_img_cross(cond)
        s_cross_v, sc_cross_v, g_cross_v, _, _, _ = self.mod_vid_cross(cond)

        x_img_normed = modulate(self.norm_img_cross(x_img), s_cross_i, sc_cross_i)
        x_vid_normed = modulate(self.norm_vid_cross(x_vid), s_cross_v, sc_cross_v)

        attn_info = None
        if return_attn:
            y_img, attn_i2v = self.cross_attn_img_to_vid(x_img_normed, x_vid_normed, return_attn=True)
            y_vid, attn_v2i = self.cross_attn_vid_to_img(x_vid_normed, x_img_normed, return_attn=True)
            attn_info = {'cross_attn_img_to_vid': attn_i2v, 'cross_attn_vid_to_img': attn_v2i}
        else:
            y_img = self.cross_attn_img_to_vid(x_img_normed, x_vid_normed)
            y_vid = self.cross_attn_vid_to_img(x_vid_normed, x_img_normed)

        x_img = x_img + (1.0 + g_cross_i[:, None, :]) * y_img
        x_vid = x_vid + (1.0 + g_cross_v[:, None, :]) * y_vid

        return x_img, x_vid, attn_info

    def _apply_mlp(
            self,
            x_img: torch.Tensor,
            x_vid: torch.Tensor,
            mlp_params_img: tuple,
            mlp_params_vid: tuple,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Apply MLP with AdaLN modulation."""
        s_mlp_i, sc_mlp_i, g_mlp_i = mlp_params_img
        s_mlp_v, sc_mlp_v, g_mlp_v = mlp_params_vid

        x_img = x_img + (1.0 + g_mlp_i[:, None, :]) * self.mlp_img(
            modulate(self.norm_img_mlp(x_img), s_mlp_i, sc_mlp_i)
        )
        x_vid = x_vid + (1.0 + g_mlp_v[:, None, :]) * self.mlp_vid(
            modulate(self.norm_vid_mlp(x_vid), s_mlp_v, sc_mlp_v)
        )
        return x_img, x_vid

    def forward(
            self,
            x_image: torch.Tensor,
            x_video: torch.Tensor,
            t_embedding: torch.Tensor,
            history: torch.Tensor,
            block_type: str,
            state: Optional[torch.Tensor] = None,
            actions: Optional[torch.Tensor] = None,
            context_mask: Optional[torch.Tensor] = None,
            return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, dict]:
        assert block_type in ["spatial", "temporal"]
        assert x_image.shape == x_video.shape

        b, t, c, n = x_image.shape

        # Build context
        context = torch.cat([state, history], dim=1) if state is not None else history

        # 1. Context cross-attention (modulated)
        x_image, x_video = self._apply_context_attention(
            x_image, x_video, context, t_embedding, context_mask, b, t, c, n
        )

        # 2. Prepare conditioning
        cond, actions_seq = self._get_conditioning(t_embedding, actions, block_type, b, t, c, n)

        # 3. Compute action attention bias for temporal blocks
        attn_bias = None
        if block_type == "temporal" and actions_seq is not None and self.use_action_bias:
            attn_bias = self._compute_action_attention_bias(actions_seq, t)

        # 4. Reshape for factorized attention
        x_image, x_video, shape_info = self._reshape_for_attention(x_image, x_video, block_type)

        # 5. Self-attention
        attn_info = {}
        x_image, x_video, self_attn_info, mlp_img, mlp_vid = self._apply_self_attention(
            x_image, x_video, cond, attn_bias=attn_bias, return_attn=return_attn
        )
        if self_attn_info:
            attn_info.update(self_attn_info)

        # 6. Cross-modal attention
        x_image, x_video, cross_attn_info = self._apply_cross_modal_attention(
            x_image, x_video, cond, return_attn=return_attn
        )
        if cross_attn_info:
            attn_info.update(cross_attn_info)

        # 7. MLP
        x_image, x_video = self._apply_mlp(x_image, x_video, mlp_img, mlp_vid)

        # 8. Restore shape
        x_image, x_video = self._restore_shape(x_image, x_video, shape_info)

        if return_attn:
            return x_image, x_video, attn_info
        return x_image, x_video


# =============================================================================
# Main Diffusion Transformer
# =============================================================================

class DiffusionTransformer(nn.Module):
    """
    Diffusion Transformer for joint image-video generation.

    Processes SD-VAE image latents and V-JEPA-2 video latents jointly,
    with optional action and state conditioning.

    Args:
        image_channels: Number of channels in image latents (SD-VAE typically 4)
        video_channels: Number of channels in video latents (V-JEPA-2 dimension)
        hidden_size: Hidden dimension for transformer
        num_heads: Number of attention heads
        n_layers: Number of transformer blocks
        dropout: Dropout rate
        cross_modal_attention: Enable cross-attention between image/video streams
        use_action_bias: Use action bias in temporal attention
        history_fusion_layers: Number of layers for history fusion
    """

    def __init__(
            self,
            image_channels: int,
            video_channels: int,
            hidden_size: int,
            num_heads: int,
            n_layers: int,
            dropout: float = 0.0,
            cross_modal_attention: bool = True,
            use_action_bias: bool = True,
            history_fusion_layers: int = 2,
    ):
        super().__init__()
        self.hidden_size = hidden_size
        self.n_layers = n_layers

        # Timestep embedding
        self.time_encoder = TimestepEmbedder(hidden_size)

        # Input projections (separate for different latent spaces)
        self.image_encoder = nn.Linear(image_channels, hidden_size)
        self.video_encoder = nn.Linear(video_channels, hidden_size)

        # Optional: learnable projection to align V-JEPA-2 to shared space
        self.video_align = nn.Sequential(
            nn.Linear(hidden_size, hidden_size),
            nn.GELU(),
            nn.Linear(hidden_size, hidden_size),
        )

        # DiT blocks with alternating spatial/temporal attention
        self.blocks = nn.ModuleList([
            DiTBlock(
                hidden_size=hidden_size,
                num_heads=num_heads,
                dropout=dropout,
                cross_modal_attention=cross_modal_attention,
                use_action_bias=use_action_bias,
            )
            for _ in range(n_layers)
        ])

        # History fusion transformer
        self.history_fusion = nn.ModuleList([
            TransformerBlock(hidden_size, num_heads, mlp_ratio=2.0)
            for _ in range(history_fusion_layers)
        ])

        # Output projections (zero-initialized for stable training)
        self.final_image_norm = nn.LayerNorm(hidden_size)
        self.final_image_linear = nn.Linear(hidden_size, image_channels)
        self.final_video_norm = nn.LayerNorm(hidden_size)
        self.final_video_linear = nn.Linear(hidden_size, video_channels)

        self._init_output_weights()

    def _init_output_weights(self):
        """Zero-initialize output projections for residual learning."""
        nn.init.zeros_(self.final_image_linear.weight)
        nn.init.zeros_(self.final_image_linear.bias)
        nn.init.zeros_(self.final_video_linear.weight)
        nn.init.zeros_(self.final_video_linear.bias)

    def encode_inputs(
            self,
            x_image: torch.Tensor,
            x_video: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Project inputs to hidden space and add positional embeddings."""
        x_image = self.image_encoder(x_image)
        x_video = self.video_encoder(x_video)
        x_video = self.video_align(x_video)

        b, t, n, c = x_image.shape
        pos = get_2d_sincos_pos_embed(self.hidden_size, (t, n), x_image.device)

        x_image = x_image + pos
        x_video = x_video + pos

        return x_image, x_video

    def encode_history(
            self,
            image_history: torch.Tensor,
            video_history: torch.Tensor,
    ) -> torch.Tensor:
        """Encode and fuse history features."""
        image_hist = self.image_encoder(image_history)
        video_hist = self.video_encoder(video_history)
        video_hist = self.video_align(video_hist)

        b, t, n, c = image_hist.shape

        # Flatten and concatenate
        img_hist_flat = image_hist.reshape(b, t * n, c)
        vid_hist_flat = video_hist.reshape(b, t * n, c)
        history_features = torch.cat([img_hist_flat, vid_hist_flat], dim=1)

        # Fuse with transformer
        for fusion_block in self.history_fusion:
            if self.training:
                history_features = checkpoint(
                    fusion_block, history_features, use_reentrant=False
                )
            else:
                history_features = fusion_block(history_features)

        return history_features

    def forward(
            self,
            x_image_noisy: torch.Tensor,
            x_video_noisy: torch.Tensor,
            image_history: torch.Tensor,
            video_history: torch.Tensor,
            timestep: torch.Tensor,
            action_tokens: Optional[torch.Tensor] = None,
            state_tokens: Optional[torch.Tensor] = None,
            return_attn: bool = False,
    ) -> tuple[torch.Tensor, torch.Tensor] | tuple[torch.Tensor, torch.Tensor, list[dict]]:
        """
        Forward pass.

        Args:
            x_image_noisy: Noisy image latents [B, T, N, C_img]
            x_video_noisy: Noisy video latents [B, T, N, C_vid]
            image_history: History image latents [B, T_hist, N, C_img]
            video_history: History video latents [B, T_hist, N, C_vid]
            timestep: Diffusion timestep [B]
            action_tokens: Optional action conditioning [B, T, hidden_size]
            state_tokens: Optional state conditioning [B, S, hidden_size]
            return_attn: Return attention maps for analysis

        Returns:
            pred_image: Predicted noise/velocity for image [B, T, N, C_img]
            pred_video: Predicted noise/velocity for video [B, T, N, C_vid]
            attn_maps: (optional) List of attention info dicts per layer
        """
        # Encode inputs
        x_image, x_video = self.encode_inputs(x_image_noisy, x_video_noisy)

        # x_image, x_video: [B, T, N, hidden] -> [B, T, C=N, N=hidden] for DiTBlock
        # Note: DiTBlock expects [B, T, C, N] where C is spatial tokens, N is hidden dim
        # Our inputs are [B, T, N, hidden] so we just rename dimensions
        # C = number of spatial patches, N = hidden dimension

        # Encode timestep
        t_embedding = self.time_encoder(torch.log(timestep + 1e-8))

        # Encode history
        history_features = self.encode_history(image_history, video_history)

        # Process through DiT blocks
        attn_maps = []
        for i, block in enumerate(self.blocks):
            block_type = "spatial" if i % 2 == 0 else "temporal"

            if self.training and not return_attn:
                # Gradient checkpointing (can't checkpoint with return_attn)
                x_image, x_video = checkpoint(
                    self._block_forward,
                    block,
                    x_image,
                    x_video,
                    t_embedding,
                    history_features,
                    state_tokens,
                    action_tokens,
                    block_type,
                    use_reentrant=False,
                )
            else:
                if return_attn:
                    x_image, x_video, attn_info = block(
                        x_image=x_image,
                        x_video=x_video,
                        t_embedding=t_embedding,
                        history=history_features,
                        state=state_tokens,
                        actions=action_tokens,
                        block_type=block_type,
                        return_attn=True,
                    )
                    attn_maps.append({'layer': i, 'type': block_type, **attn_info})
                else:
                    x_image, x_video = block(
                        x_image=x_image,
                        x_video=x_video,
                        t_embedding=t_embedding,
                        history=history_features,
                        state=state_tokens,
                        actions=action_tokens,
                        block_type=block_type,
                    )

        # Output projections
        x_image = self.final_image_norm(x_image)
        x_image = self.final_image_linear(x_image)
        x_video = self.final_video_norm(x_video)
        x_video = self.final_video_linear(x_video)

        if return_attn:
            return x_image, x_video, attn_maps
        return x_image, x_video

    @staticmethod
    def _block_forward(
            block: DiTBlock,
            x_image: torch.Tensor,
            x_video: torch.Tensor,
            t_embedding: torch.Tensor,
            history: torch.Tensor,
            state: Optional[torch.Tensor],
            actions: Optional[torch.Tensor],
            block_type: str,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Static method for checkpointing."""
        return block(
            x_image=x_image,
            x_video=x_video,
            t_embedding=t_embedding,
            history=history,
            state=state,
            actions=actions,
            block_type=block_type,
        )


# =============================================================================
# Analysis Utilities
# =============================================================================

class DiffusionTransformerAnalyzer:
    """Utilities for analyzing the DiffusionTransformer."""

    @staticmethod
    def analyze_stream_contribution(
            model: DiffusionTransformer,
            x_image_noisy: torch.Tensor,
            x_video_noisy: torch.Tensor,
            image_history: torch.Tensor,
            video_history: torch.Tensor,
            timestep: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        """
        Ablation study: compare outputs with/without video stream.
        """
        model.eval()

        with torch.no_grad():
            # Full model
            out_img_full, out_vid_full = model(
                x_image_noisy, x_video_noisy,
                image_history, video_history, timestep
            )

            # Zero out video stream
            x_video_zero = torch.zeros_like(x_video_noisy)
            video_history_zero = torch.zeros_like(video_history)
            out_img_no_vid, out_vid_no_vid = model(
                x_image_noisy, x_video_zero,
                image_history, video_history_zero, timestep
            )

            # Noise video stream
            x_video_noise = torch.randn_like(x_video_noisy)
            video_history_noise = torch.randn_like(video_history)
            out_img_noise_vid, out_vid_noise_vid = model(
                x_image_noisy, x_video_noise,
                image_history, video_history_noise, timestep
            )

        return {
            'full_image': out_img_full,
            'full_video': out_vid_full,
            'no_video_image': out_img_no_vid,
            'noise_video_image': out_img_noise_vid,
            'image_diff_no_video': (out_img_full - out_img_no_vid).abs().mean(),
            'image_diff_noise_video': (out_img_full - out_img_noise_vid).abs().mean(),
        }

    @staticmethod
    def compute_attention_statistics(
            model: DiffusionTransformer,
            x_image_noisy: torch.Tensor,
            x_video_noisy: torch.Tensor,
            image_history: torch.Tensor,
            video_history: torch.Tensor,
            timestep: torch.Tensor,
    ) -> dict[str, float]:
        """Compute attention entropy statistics across layers."""
        model.eval()

        with torch.no_grad():
            _, _, attn_maps = model(
                x_image_noisy, x_video_noisy,
                image_history, video_history, timestep,
                return_attn=True,
            )

        def entropy(attn: torch.Tensor) -> float:
            eps = 1e-8
            return -(attn * (attn + eps).log()).sum(dim=-1).mean().item()

        stats = {}
        for layer_info in attn_maps:
            layer_idx = layer_info['layer']
            block_type = layer_info['type']

            if 'self_attn_img' in layer_info:
                stats[f'layer_{layer_idx}_{block_type}_self_img_entropy'] = entropy(
                    layer_info['self_attn_img']
                )
            if 'self_attn_vid' in layer_info:
                stats[f'layer_{layer_idx}_{block_type}_self_vid_entropy'] = entropy(
                    layer_info['self_attn_vid']
                )
            if 'cross_attn_img_to_vid' in layer_info:
                stats[f'layer_{layer_idx}_{block_type}_cross_i2v_entropy'] = entropy(
                    layer_info['cross_attn_img_to_vid']
                )
            if 'cross_attn_vid_to_img' in layer_info:
                stats[f'layer_{layer_idx}_{block_type}_cross_v2i_entropy'] = entropy(
                    layer_info['cross_attn_vid_to_img']
                )

        return stats


# =============================================================================
# Example Usage
# =============================================================================

if __name__ == "__main__":
    # Configuration
    batch_size = 2
    num_frames = 4
    num_patches = 16  # spatial patches per frame
    image_channels = 4  # SD-VAE latent channels
    video_channels = 768  # V-JEPA-2 embedding dim
    hidden_size = 512
    num_heads = 8
    n_layers = 12
    history_frames = 2

    # Create model
    model = DiffusionTransformer(
        image_channels=image_channels,
        video_channels=video_channels,
        hidden_size=hidden_size,
        num_heads=num_heads,
        n_layers=n_layers,
        dropout=0.1,
        cross_modal_attention=True,
        use_action_bias=True,
    )

    # Dummy inputs
    x_image_noisy = torch.randn(batch_size, num_frames, num_patches, image_channels)
    x_video_noisy = torch.randn(batch_size, num_frames, num_patches, video_channels)
    image_history = torch.randn(batch_size, history_frames, num_patches, image_channels)
    video_history = torch.randn(batch_size, history_frames, num_patches, video_channels)
    timestep = torch.rand(batch_size)
    action_tokens = torch.randn(batch_size, num_frames, hidden_size)
    state_tokens = torch.randn(batch_size, 4, hidden_size)

    # Forward pass
    pred_image, pred_video = model(
        x_image_noisy=x_image_noisy,
        x_video_noisy=x_video_noisy,
        image_history=image_history,
        video_history=video_history,
        timestep=timestep,
        action_tokens=action_tokens,
        state_tokens=state_tokens,
    )

    print(f"Input image shape: {x_image_noisy.shape}")
    print(f"Input video shape: {x_video_noisy.shape}")
    print(f"Output image shape: {pred_image.shape}")
    print(f"Output video shape: {pred_video.shape}")

    # Analysis
    print("\nRunning ablation analysis...")
    analyzer = DiffusionTransformerAnalyzer()
    ablation = analyzer.analyze_stream_contribution(
        model, x_image_noisy, x_video_noisy,
        image_history, video_history, timestep
    )
    print(f"Image diff (no video): {ablation['image_diff_no_video']:.4f}")
    print(f"Image diff (noise video): {ablation['image_diff_noise_video']:.4f}")

    print("\nComputing attention statistics...")
    attn_stats = analyzer.compute_attention_statistics(
        model, x_image_noisy, x_video_noisy,
        image_history, video_history, timestep
    )
    for key, value in list(attn_stats.items())[:6]:
        print(f"{key}: {value:.4f}")
