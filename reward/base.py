"""
Reward interface shared by every reward estimator used in the dream-and-refine loop.

A reward scores whole dreamed futures [B, h, N, C] in the context of one
decision (RewardContext) and returns one value per candidate [B], higher is
better. Two flags tell the loop how a reward can be used:

- differentiable: gradients w.r.t. the dreamed latents are meaningful, so the
  reward can drive gradient refinement. Non-differentiable rewards (e.g. a
  pixel-space VLM judge) are restricted to best-of-N selection.
- needs_pixels: the reward reads decoded RGB frames. The Dreamer then decodes
  the dream with the world model's image decoder (no gradients) and passes the
  frames as `dream_frames`.

See review/REWARD_IMPL_PLAN.md (Phase 1) for the design.
"""

from __future__ import annotations

import dataclasses
from typing import Protocol, runtime_checkable

import torch


@dataclasses.dataclass
class RewardContext:
    """Per-decision information a reward may condition on.

    task: language instruction (None on PushT)
    task_embedding: [E] frozen text embedding of `task`, cached per episode
    current_latent: [N, C] latent of the current state (dream frame 0 or the
        real frame at t)
    prefix_frames: [P, H, W, 3] uint8 real frames (episode first frame plus a
        subsampled real history), for pixel judges that score a trajectory
    frame_indices: dream frames the loop asks to be scored (derived from the
        knot layout, e.g. the end of the executed window). Rewards that score
        the whole dream may ignore it.
    """

    task: str | None = None
    task_embedding: torch.Tensor | None = None
    current_latent: torch.Tensor | None = None
    prefix_frames: torch.Tensor | None = None
    frame_indices: list[int] | None = None

    def with_frames(self, frame_indices: list[int]) -> RewardContext:
        return dataclasses.replace(self, frame_indices=list(frame_indices))


@runtime_checkable
class RewardModel(Protocol):
    """What the refinement loop needs from a reward estimator.

    score(dream_latents [B, h, N, C], ctx, dream_frames [B, h, H, W, 3] | None) -> [B]
    encode_current(frame [224, 224, 3] in [-1, 1]) -> latent [N, C]

    Optional: score_with_uncertainty(...) -> (mean [B], std [B] | None), for
    ensembles. Use the module-level score_with_uncertainty() to call it.
    """

    differentiable: bool
    needs_pixels: bool

    def score(
        self,
        dream_latents: torch.Tensor,
        ctx: RewardContext,
        dream_frames: torch.Tensor | None = None,
    ) -> torch.Tensor: ...

    def encode_current(self, frame: torch.Tensor) -> torch.Tensor: ...


def score_with_uncertainty(
    reward: RewardModel,
    dream_latents: torch.Tensor,
    ctx: RewardContext,
    dream_frames: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """(mean, std) when the reward provides an uncertainty, else (score, None)."""
    fn = getattr(reward, "score_with_uncertainty", None)
    if fn is not None:
        return fn(dream_latents, ctx, dream_frames)
    return reward.score(dream_latents, ctx, dream_frames), None


def select_frames(dream_latents: torch.Tensor, frame_indices: list[int] | None) -> torch.Tensor:
    """Frames [B, k, N, C] of the dream at `frame_indices` (all frames if None).

    A suffix of the frame axis is sliced (not gathered), which keeps the
    pre-review legacy path bit-identical.
    """
    if frame_indices is None:
        return dream_latents
    idx = list(frame_indices)
    h = dream_latents.shape[1]
    if idx == list(range(h - len(idx), h)):
        return dream_latents[:, -len(idx):]
    return dream_latents[:, idx]


class GlobalLatentReward:
    """RewardModel view of reward.latent_reward.LatentReward (unchanged).

    Scores the frames in ctx.frame_indices with LatentReward.calibrated() and
    averages over them. encode_current() uses the world model's own image
    encoder, the space the goal/baseline anchors live in.
    """

    differentiable = True
    needs_pixels = False

    def __init__(self, latent_reward, predictor):
        self.inner = latent_reward
        self.predictor = predictor

    def score(
        self,
        dream_latents: torch.Tensor,
        ctx: RewardContext,
        dream_frames: torch.Tensor | None = None,
    ) -> torch.Tensor:
        frames = select_frames(dream_latents, ctx.frame_indices)
        return self.inner.calibrated(frames).mean(dim=-1)

    def per_frame(self, latents: torch.Tensor) -> torch.Tensor:
        """Calibrated reward of each frame: [..., N, C] -> [...] (diagnostics)."""
        return self.inner.calibrated(latents)

    @torch.no_grad()
    def encode_current(self, frame: torch.Tensor) -> torch.Tensor:
        dev = next(self.predictor.parameters()).device
        return self.predictor.encode_history(frame.to(dev).view(1, 1, *frame.shape[-3:]))[0, 0]


def as_reward_model(reward, predictor) -> RewardModel:
    """Wrap a bare LatentReward (anything with .calibrated) as a RewardModel."""
    if isinstance(reward, RewardModel):
        return reward
    if hasattr(reward, "calibrated"):
        return GlobalLatentReward(reward, predictor)
    raise TypeError(f"{type(reward).__name__} does not implement RewardModel")
