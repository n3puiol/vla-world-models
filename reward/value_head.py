"""
Latent value head: a small differentiable reward on world-model latents.

LatentValueHead reads the current latent and a few dreamed frames, each a
[N, C] token grid (CNN 14x14x8 or SD-VAE 28x28x4), and predicts

- value: the main reward (PushT: coverage; LIBERO: normalized
  steps-to-success or the Monte Carlo return G_out)
- success_logit: episode success
- teacher_progress: auxiliary Robometer progress (LIBERO; reward only in the
  teacher-only ablation)

ValueHeadReward wraps an ensemble of K heads as a RewardModel (reward/base.py):
score = mean - k * std over the ensemble, differentiable w.r.t. the dream, so
it drives both gradient refinement and best-of-N. It stores the world model it
was trained against (state-dict hash and EMA/raw weights, from
models/provenance.py) and refuses to load against a different one.

See review/REWARD_IMPL_PLAN.md (Phases 3 and 5) and review/VALUE_HEAD.md.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from reward.base import RewardContext

CHECKPOINT_FORMAT = "latent_value_head/v1"
OUTPUTS = ("value", "success_logit", "teacher_progress")
SIGNALS = ("value", "teacher_progress")

# Frame roles (token-type embeddings)
ROLE_CURRENT, ROLE_WINDOW, ROLE_LAST = 0, 1, 2
NUM_ROLES = 3


# ---------------------------------------------------------------------------
# Frame selection (shared by training and scoring)
# ---------------------------------------------------------------------------


def scored_frame_indices(h: int, frame_indices: Sequence[int] | None, include_last: bool = True) -> list[int]:
    """Sorted, de-duplicated dream frames the head reads (the last frame added).

    Negative indices count from the end. None means the last frame only.
    """
    idx = [] if frame_indices is None else [int(i) + h if int(i) < 0 else int(i) for i in frame_indices]
    for i in idx:
        if not 0 <= i < h:
            raise IndexError(f"frame index {i} out of range for a dream of {h} frames")
    if include_last or not idx:
        idx.append(h - 1)
    return sorted(set(idx))


def frame_roles(n_scored: int) -> torch.Tensor:
    """Roles [1 + n_scored]: current, then end-of-window frames, then the last frame."""
    return torch.tensor([ROLE_CURRENT] + [ROLE_WINDOW] * (n_scored - 1) + [ROLE_LAST], dtype=torch.long)


def gather_inputs(
    dream_latents: torch.Tensor,
    current_latent: torch.Tensor | None,
    frame_indices: Sequence[int] | None,
    include_last: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Head inputs from a dream.

    Args:
        dream_latents: [B, h, N, C]
        current_latent: [N, C] or [B, N, C]; None uses dream frame 0 (the
            current state in the closed loop's layout)
        frame_indices: dream frames to score (see scored_frame_indices)

    Returns:
        frames [B, 1 + F, N, C] (current first) and roles [1 + F]
    """
    b, h = dream_latents.shape[:2]
    idx = scored_frame_indices(h, frame_indices, include_last)
    sel = dream_latents[:, idx]
    if current_latent is None:
        cur = dream_latents[:, 0]
    else:
        cur = current_latent.to(device=dream_latents.device, dtype=dream_latents.dtype)
        if cur.dim() == 2:
            cur = cur.unsqueeze(0)
        if cur.shape[-2:] != dream_latents.shape[-2:]:
            raise ValueError(
                f"current latent {tuple(cur.shape[-2:])} does not match dream frames {tuple(dream_latents.shape[-2:])}"
            )
        cur = cur.expand(b, -1, -1)
    frames = torch.cat([cur.unsqueeze(1), sel], dim=1)
    return frames, frame_roles(len(idx)).to(dream_latents.device)


# ---------------------------------------------------------------------------
# Head
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class ValueHeadConfig:
    """Architecture of one LatentValueHead.

    latent_channels: C of the latent grid (8 for the CNN, 4 for SD-VAE)
    num_tokens: N = s * s tokens per frame (196 or 784)
    token_patch: merge p x p neighbouring tokens into one (channels
        concatenated) before the projection; 2 turns a 28x28x4 grid into
        14x14x16 (16x less attention), or the 14x14x8 CNN grid into 7x7x32
    task_dim: size of the task embedding (None: no task input, e.g. PushT)
    n_members: output heads on the shared trunk. 1 is one ensemble member
        per LatentValueHead; K > 1 is the shared-trunk ensemble
        (ensemble.shared_trunk), K output MLPs on one encoder
    """

    latent_channels: int
    num_tokens: int
    d_model: int = 128
    n_layers: int = 2
    n_heads: int = 4
    ff_mult: int = 4
    dropout: float = 0.0
    token_patch: int = 1
    task_dim: int | None = None
    n_members: int = 1

    @property
    def grid(self) -> int:
        s = math.isqrt(self.num_tokens)
        if s * s != self.num_tokens:
            raise ValueError(f"num_tokens={self.num_tokens} is not a perfect square")
        return s


class LatentValueHead(nn.Module):
    """Transformer value head over current + dreamed latent frames.

    forward(frames [B, F, N, C], roles [F], task_emb [B, E] | None)
        -> {"value": [B], "success_logit": [B], "teacher_progress": [B]}
    With cfg.n_members = M > 1 every output is [M, B] (one row per output
    MLP of the shared trunk); member_outputs() gives [M, B] in both cases.
    """

    def __init__(self, cfg: ValueHeadConfig):
        super().__init__()
        self.cfg = cfg
        s, p = cfg.grid, cfg.token_patch
        if s % p:
            raise ValueError(f"grid {s}x{s} is not divisible by token_patch={p}")
        self.patch_grid = s // p
        d = cfg.d_model
        c = cfg.latent_channels

        # Per-channel input normalization, set from the training data
        self.register_buffer("latent_mean", torch.zeros(c))
        self.register_buffer("latent_std", torch.ones(c))

        self.proj = nn.Linear(c * p * p, d)
        self.pos_row = nn.Parameter(torch.randn(self.patch_grid, d) * 0.02)
        self.pos_col = nn.Parameter(torch.randn(self.patch_grid, d) * 0.02)
        self.role = nn.Embedding(NUM_ROLES, d)
        nn.init.normal_(self.role.weight, std=0.02)

        layer = nn.TransformerEncoderLayer(
            d, cfg.n_heads, d * cfg.ff_mult, cfg.dropout,
            activation="gelu", batch_first=True, norm_first=True,
        )
        self.encoder = nn.TransformerEncoder(layer, cfg.n_layers, enable_nested_tensor=False)
        self.norm = nn.LayerNorm(d)

        self.query = nn.Parameter(torch.randn(1, d) * 0.02)
        if cfg.task_dim:
            # FiLM on the token projection; zero init = identity at the start
            self.film = nn.Linear(cfg.task_dim, 2 * d)
            nn.init.zeros_(self.film.weight)
            nn.init.zeros_(self.film.bias)
            self.task_query = nn.Linear(cfg.task_dim, d)
        else:
            self.film = None
            self.task_query = None
        self.pool = nn.MultiheadAttention(d, cfg.n_heads, dropout=cfg.dropout, batch_first=True)
        if cfg.n_members < 1:
            raise ValueError(f"n_members must be >= 1, got {cfg.n_members}")
        if cfg.n_members == 1:
            self.out = self._out_mlp(d)
        else:
            self.out = nn.ModuleList([self._out_mlp(d) for _ in range(cfg.n_members)])

    @staticmethod
    def _out_mlp(d: int) -> nn.Sequential:
        return nn.Sequential(nn.LayerNorm(d), nn.Linear(d, d), nn.GELU(), nn.Linear(d, len(OUTPUTS)))

    @torch.no_grad()
    def set_normalization(self, mean: torch.Tensor, std: torch.Tensor) -> None:
        self.latent_mean.copy_(mean.to(self.latent_mean))
        self.latent_std.copy_(std.to(self.latent_std).clamp(min=1e-6))

    def _tokens(self, frames: torch.Tensor) -> torch.Tensor:
        """[B, F, N, C] -> [B, F, n, p*p*C] after normalization and patch merging."""
        b, f, n, c = frames.shape
        if n != self.cfg.num_tokens or c != self.cfg.latent_channels:
            raise ValueError(
                f"expected latents [..., {self.cfg.num_tokens}, {self.cfg.latent_channels}], got {tuple(frames.shape)}"
            )
        x = (frames.float() - self.latent_mean) / self.latent_std
        p = self.cfg.token_patch
        if p == 1:
            return x
        g = self.patch_grid
        x = x.view(b, f, g, p, g, p, c).permute(0, 1, 2, 4, 3, 5, 6)
        return x.reshape(b, f, g * g, p * p * c)

    def forward(
        self,
        frames: torch.Tensor,
        roles: torch.Tensor,
        task_emb: torch.Tensor | None = None,
    ) -> dict[str, torch.Tensor]:
        b, f = frames.shape[:2]
        if roles.shape != (f,):
            raise ValueError(f"roles {tuple(roles.shape)} do not match {f} frames")
        if self.film is not None and task_emb is None:
            raise ValueError("this head is task-conditioned; pass task_emb")
        x = self.proj(self._tokens(frames))  # [B, F, n, d]
        if self.film is not None:
            gamma, beta = self.film(task_emb.float()).chunk(2, dim=-1)
            x = x * (1 + gamma[:, None, None]) + beta[:, None, None]
        pos = (self.pos_row[:, None] + self.pos_col[None, :]).reshape(-1, x.shape[-1])  # [n, d]
        x = x + pos[None, None] + self.role(roles)[None, :, None]
        x = self.norm(self.encoder(x.reshape(b, -1, x.shape[-1])))

        q = self.query.expand(b, -1)
        if self.task_query is not None:
            q = q + self.task_query(task_emb.float())
        pooled, _ = self.pool(q.unsqueeze(1), x, x, need_weights=False)
        pooled = pooled.squeeze(1)
        if self.cfg.n_members == 1:
            y = self.out(pooled)
            return {name: y[:, i] for i, name in enumerate(OUTPUTS)}
        y = torch.stack([mlp(pooled) for mlp in self.out])  # [M, B, outputs]
        return {name: y[..., i] for i, name in enumerate(OUTPUTS)}


def member_outputs(
    head: LatentValueHead, frames: torch.Tensor, roles: torch.Tensor, task_emb: torch.Tensor | None = None
) -> dict[str, torch.Tensor]:
    """Outputs of every ensemble member of one head: {name: [M, B]}."""
    out = head(frames, roles, task_emb)
    if head.cfg.n_members == 1:
        return {k: v.unsqueeze(0) for k, v in out.items()}
    return out


def count_parameters(module: nn.Module) -> int:
    return sum(p.numel() for p in module.parameters())


# ---------------------------------------------------------------------------
# World-model provenance
# ---------------------------------------------------------------------------


class ProvenanceMismatch(ValueError):
    """The value head was trained on latents of a different world model."""


def world_model_fingerprint(source: Any) -> dict[str, Any]:
    """What identifies the world model whose latents a head reads.

    Accepts a Predictor (its `checkpoint_info`, set by
    models.checkpoint.load_predictor), a checkpoint_info dict, or a record
    from models.provenance.provenance() (its "checkpoint" entry).
    """
    if source is None:
        return {}
    info = getattr(source, "checkpoint_info", source)
    if isinstance(info, dict) and "checkpoint" in info and isinstance(info["checkpoint"], dict):
        info = info["checkpoint"]
    if not isinstance(info, dict):
        return {}
    return {k: info.get(k) for k in ("state_dict_sha256", "weights", "path", "step")}


def check_world_model(stored: dict[str, Any], actual: dict[str, Any]) -> None:
    """Raise ProvenanceMismatch unless the state-dict hash and weights (EMA/raw) agree."""
    if not stored or not stored.get("state_dict_sha256"):
        raise ProvenanceMismatch("the value head records no world-model hash")
    if not actual or not actual.get("state_dict_sha256"):
        raise ProvenanceMismatch("the world model has no state-dict hash (load it with load_predictor)")
    for key in ("state_dict_sha256", "weights"):
        if stored.get(key) != actual.get(key):
            raise ProvenanceMismatch(
                f"world-model {key} differs: head trained on {stored.get(key)!r} "
                f"({stored.get('path')}), loading against {actual.get(key)!r} ({actual.get('path')})"
            )


# ---------------------------------------------------------------------------
# Reward
# ---------------------------------------------------------------------------


class ValueHeadReward:
    """Ensemble of LatentValueHeads as a RewardModel.

    score = mean - k * std of the chosen signal over the K members: K full
    heads, or one shared-trunk head with K output MLPs (cfg.n_members = K).

    Args:
        heads: the ensemble members (same config)
        k: pessimism; 0 scores the ensemble mean
        signal: "value" (default) or "teacher_progress" (teacher-only ablation)
        frame_indices: frames to score when the context gives none
        text_embedder: embeds ctx.task when ctx.task_embedding is missing
        predictor: world model used by encode_current()
        world_model: fingerprint the heads were trained against (kept for
            save/inspection; checked by load())
    """

    differentiable = True
    needs_pixels = False

    def __init__(
        self,
        heads: Sequence[LatentValueHead] | nn.ModuleList,
        k: float = 1.0,
        signal: str = "value",
        frame_indices: Sequence[int] | None = None,
        text_embedder=None,
        predictor=None,
        world_model: dict[str, Any] | None = None,
        include_last: bool = True,
        meta: dict[str, Any] | None = None,
    ):
        if signal not in SIGNALS:
            raise ValueError(f"signal must be one of {SIGNALS}, got {signal!r}")
        self.heads = heads if isinstance(heads, nn.ModuleList) else nn.ModuleList(heads)
        if len(self.heads) == 0:
            raise ValueError("empty ensemble")
        self.heads.eval()
        self.heads.requires_grad_(False)
        self.k = float(k)
        self.signal = signal
        self.frame_indices = None if frame_indices is None else list(frame_indices)
        self.include_last = include_last
        self.text_embedder = text_embedder
        self.predictor = predictor
        self.world_model = dict(world_model or {})
        self.meta = dict(meta or {})

    @property
    def config(self) -> ValueHeadConfig:
        return self.heads[0].cfg

    @property
    def device(self) -> torch.device:
        return next(self.heads.parameters()).device

    def to(self, device) -> ValueHeadReward:
        self.heads.to(device)
        return self

    def _task_embedding(self, ctx: RewardContext, b: int, device) -> torch.Tensor | None:
        if not self.config.task_dim:
            return None
        emb = ctx.task_embedding
        if emb is None:
            if ctx.task is None or self.text_embedder is None:
                raise ValueError("task-conditioned value head: set ctx.task_embedding, or ctx.task and a text_embedder")
            emb = self.text_embedder.embed(ctx.task)
        emb = emb.to(device=device, dtype=torch.float32)
        if emb.dim() == 1:
            emb = emb.unsqueeze(0)
        return emb.expand(b, -1)

    def ensemble_outputs(self, dream_latents: torch.Tensor, ctx: RewardContext) -> dict[str, torch.Tensor]:
        """Every output of every head: {name: [K, B]}."""
        idx = ctx.frame_indices if ctx.frame_indices is not None else self.frame_indices
        frames, roles = gather_inputs(dream_latents, ctx.current_latent, idx, self.include_last)
        task = self._task_embedding(ctx, frames.shape[0], frames.device)
        outs = [member_outputs(head, frames, roles, task) for head in self.heads]
        return {name: torch.cat([o[name] for o in outs]) for name in OUTPUTS}

    def score_with_uncertainty(
        self,
        dream_latents: torch.Tensor,
        ctx: RewardContext,
        dream_frames: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(ensemble mean [B], ensemble std [B]) of the signal."""
        v = self.ensemble_outputs(dream_latents, ctx)[self.signal]
        if v.shape[0] == 1:
            return v[0], torch.zeros_like(v[0])
        return v.mean(dim=0), v.std(dim=0)

    def score(
        self,
        dream_latents: torch.Tensor,
        ctx: RewardContext,
        dream_frames: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mean, std = self.score_with_uncertainty(dream_latents, ctx, dream_frames)
        return mean - self.k * std

    @torch.no_grad()
    def encode_current(self, frame: torch.Tensor) -> torch.Tensor:
        if self.predictor is None:
            raise RuntimeError("encode_current needs the world model: pass predictor=")
        dev = next(self.predictor.parameters()).device
        return self.predictor.encode_history(frame.to(dev).view(1, 1, *frame.shape[-3:]))[0, 0]

    # ------------------------------------------------------------ persistence

    def state(self) -> dict[str, Any]:
        """Checkpoint dict (see save_value_head)."""
        return {
            "format": CHECKPOINT_FORMAT,
            "head_config": dataclasses.asdict(self.config),
            "state_dicts": [{k: v.detach().cpu() for k, v in h.state_dict().items()} for h in self.heads],
            "k": self.k,
            "signal": self.signal,
            "frame_indices": self.frame_indices,
            "include_last": self.include_last,
            "text_embedder": None if self.text_embedder is None else self.text_embedder.spec(),
            "world_model": self.world_model,
            "meta": self.meta,
        }

    def save(self, path: str | Path) -> None:
        save_value_head(self.state(), path)

    @classmethod
    def load(
        cls,
        path: str | Path,
        predictor=None,
        world_model: Any = None,
        device: str | torch.device = "cpu",
        k: float | None = None,
        signal: str | None = None,
        text_embedder=None,
        allow_unverified: bool = False,
    ) -> ValueHeadReward:
        """Load an ensemble checkpoint and check it against the world model.

        The world model is `world_model` (a fingerprint, checkpoint_info or
        provenance dict) or else `predictor`. With neither, loading fails
        unless allow_unverified=True. A mismatch raises ProvenanceMismatch.
        """
        ckpt = torch.load(path, map_location="cpu", weights_only=True)
        if ckpt.get("format") != CHECKPOINT_FORMAT:
            raise ValueError(f"{path}: not a {CHECKPOINT_FORMAT} checkpoint")
        stored = ckpt.get("world_model") or {}
        actual = world_model_fingerprint(world_model if world_model is not None else predictor)
        if actual or not allow_unverified:
            check_world_model(stored, actual)
        cfg = ValueHeadConfig(**ckpt["head_config"])
        heads = []
        for sd in ckpt["state_dicts"]:
            head = LatentValueHead(cfg)
            head.load_state_dict(sd)
            heads.append(head)
        if text_embedder is None and ckpt.get("text_embedder"):
            from reward.text_embed import make_text_embedder

            text_embedder = make_text_embedder(ckpt["text_embedder"], device=device)
        reward = cls(
            heads,
            k=ckpt.get("k", 1.0) if k is None else k,
            signal=ckpt.get("signal", "value") if signal is None else signal,
            frame_indices=ckpt.get("frame_indices"),
            text_embedder=text_embedder,
            predictor=predictor,
            world_model=stored,
            include_last=ckpt.get("include_last", True),
            meta=ckpt.get("meta"),
        )
        return reward.to(device)


def save_value_head(state: dict[str, Any], path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(state, path)
