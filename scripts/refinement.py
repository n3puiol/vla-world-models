"""
Planning-and-refinement machinery (Algorithm 1) for closed-loop evaluation.

Pieces:
- ActionSpaceMapper: env action/state units <-> world-model normalized [-1, 1]
  (faithful replica of data/utils.py Observation._normalize and its inverse)
- FrameBuffer: rolling buffer of env frames (and, optionally, their latents)
  providing the world model's history window at the checkpoint's history
  offsets (legacy layout: {-15, -12, -9, -6, -3})
- RewardModel / RewardContext (reward/base.py, re-exported here): the
  interface the loop needs from a reward estimator (score whole dreamed
  futures in a per-decision context; flags for differentiability and pixel
  input); GlobalLatentReward (alias LatentRewardAdapter) wraps
  reward/latent_reward.py:LatentReward without changing it
- KnotLayout: which policy-chunk indices the world model sees (knots), which
  of them affect executed actions, and which dreamed frame is scored
- Dreamer: predictor + reward wrapper scoring candidate action knots
- refine(): one decision for any condition (gradient refinement, Gaussian
  best-of-N, the controls), sharing the trigger, the step rule and the
  fresh-noise acceptance test
- refine_gradient / refine_best_of_n: thin wrappers kept for callers of the
  old API

Legacy behaviour (the runs before the review) is RefineConfig.legacy():
all knots optimized, last dreamed frame scored, Adam with the last iterate,
in-sample acceptance, real-frame r_now.
"""

from __future__ import annotations

import dataclasses
import math
import sys
import time
from collections import deque
from collections.abc import Callable
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.utils import NormStat  # noqa: E402
from reward.base import (  # noqa: E402, F401
    GlobalLatentReward,
    RewardContext,
    RewardModel,
    as_reward_model,
    score_with_uncertainty,
    select_frames,
)

# Old name, kept for callers of the pre-v2 API
LatentRewardAdapter = GlobalLatentReward


class ActionSpaceMapper:
    """Affine maps between env units and world-model normalized space.

    Replicates Observation._normalize (z-score then min-max on z-scored
    bounds, which composes to plain min-max) and provides the exact inverse.
    """

    def __init__(self, action_stat: NormStat, state_stat: NormStat, device: torch.device):
        self.device = device
        self._action = self._affine_params(action_stat)
        self._state = self._affine_params(state_stat)

    def _affine_params(self, stat: NormStat) -> tuple[torch.Tensor, torch.Tensor]:
        t = stat.get_tensors(len(stat.mean), torch.float32, self.device)
        mean, std = t["mean"], t["std"].clamp(min=1e-6)
        z_min = (t["min"] - mean) / std
        z_span = ((t["max"] - mean) / std - z_min).clamp(min=1e-6)
        # norm = 2 * ((x - mean)/std - z_min) / z_span - 1 = scale * x + shift
        scale = 2.0 / (z_span * std)
        shift = -2.0 * (mean / std + z_min) / z_span - 1.0
        return scale, shift

    def env_to_model_action(self, x: torch.Tensor) -> torch.Tensor:
        scale, shift = self._action
        return (scale * x.to(self.device) + shift).clamp(-1.0, 1.0)

    def model_to_env_action(self, x_norm: torch.Tensor) -> torch.Tensor:
        scale, shift = self._action
        return (x_norm.to(self.device) - shift) / scale

    def env_to_model_state(self, x: torch.Tensor) -> torch.Tensor:
        scale, shift = self._state
        return (scale * x.to(self.device) + shift).clamp(-1.0, 1.0)


class FrameBuffer:
    """Rolling buffer of env frames for the world model's history window.

    Frames are stored as [224, 224, 3] float32 in [-1, 1] (the loader's
    pipeline: bilinear resize to 224, scale from [0, 255]). At episode start
    the buffer is seeded with repeats of the first frame.

    With an `encoder` (a callable [B, T, H, W, C] -> [B, T, N, C], e.g.
    Predictor.encode_history) each frame is encoded once on push and
    history_latents() reads the latent ring buffer instead of re-encoding the
    whole window at every decision.

    With `raw_history > 0` the buffer also keeps the episode's first frame and
    the last `raw_history` raw uint8 frames, for prefix_frames() (the real
    trajectory prefix that pixel-space reward judges score dreams against).
    """

    def __init__(
        self,
        history_offsets: tuple[int, ...] | list[int],
        device: torch.device,
        encoder: Callable[[torch.Tensor], torch.Tensor] | None = None,
        preprocess_on_device: bool = False,
        raw_history: int = 0,
    ):
        self.offsets = sorted(history_offsets)  # e.g. (-15, -12, -9, -6, -3)
        if self.offsets[-1] > 0:
            raise ValueError(f"history offsets must be <= 0: {self.offsets}")
        self.maxlen = -self.offsets[0] + 1
        self.device = device
        self.encoder = encoder
        self.preprocess_on_device = preprocess_on_device
        self._frames: deque[torch.Tensor] = deque(maxlen=self.maxlen)
        self._latents: deque[torch.Tensor] = deque(maxlen=self.maxlen)
        self.raw_history = raw_history
        self._raw: deque[np.ndarray] = deque(maxlen=max(raw_history, 1))
        self._first_raw: np.ndarray | None = None

    @staticmethod
    def preprocess(frame_hwc_uint8: np.ndarray, device: torch.device | None = None) -> torch.Tensor:
        """[H, W, 3] uint8 -> [224, 224, 3] float32 in [-1, 1] (loader pipeline).

        With `device`, the uint8 frame is moved first and resized there.
        """
        x = torch.from_numpy(np.ascontiguousarray(frame_hwc_uint8))
        if device is not None:
            x = x.to(device, non_blocking=True)
        x = x.float().permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = x.squeeze(0).permute(1, 2, 0)  # [224, 224, 3]
        return x / 255.0 * 2.0 - 1.0

    def _prep(self, frame_hwc_uint8: np.ndarray) -> torch.Tensor:
        if self.preprocess_on_device:
            return self.preprocess(frame_hwc_uint8, self.device)
        return self.preprocess(frame_hwc_uint8).to(self.device)

    @torch.no_grad()
    def _encode(self, frame: torch.Tensor) -> torch.Tensor:
        return self.encoder(frame.view(1, 1, *frame.shape))[0, 0]  # [N, C]

    def reset(self, frame_hwc_uint8: np.ndarray) -> None:
        self._frames.clear()
        self._latents.clear()
        self._raw.clear()
        if self.raw_history > 0:
            self._first_raw = np.array(frame_hwc_uint8, copy=True)
            self._raw.append(self._first_raw)
        first = self._prep(frame_hwc_uint8)
        lat = self._encode(first) if self.encoder is not None else None
        for _ in range(self.maxlen):
            self._frames.append(first)
            if lat is not None:
                self._latents.append(lat)

    def push(self, frame_hwc_uint8: np.ndarray) -> None:
        if self.raw_history > 0:
            self._raw.append(np.array(frame_hwc_uint8, copy=True))
        frame = self._prep(frame_hwc_uint8)
        self._frames.append(frame)
        if self.encoder is not None:
            self._latents.append(self._encode(frame))

    def _gather(self, buf: deque) -> list[torch.Tensor]:
        return [buf[len(buf) - 1 + off] for off in self.offsets]

    def history(self) -> torch.Tensor:
        """[1, len(offsets), 224, 224, 3]; offset 0 = newest frame."""
        return torch.stack(self._gather(self._frames)).unsqueeze(0)

    def history_latents(self) -> torch.Tensor:
        """[1, len(offsets), N, C] from the latent ring buffer."""
        if self.encoder is None:
            raise RuntimeError("FrameBuffer was built without an encoder")
        return torch.stack(self._gather(self._latents)).unsqueeze(0)

    def current(self) -> torch.Tensor:
        """Newest frame [224, 224, 3]."""
        return self._frames[-1]

    def current_latent(self) -> torch.Tensor | None:
        """Latent of the newest frame [N, C] (None without an encoder)."""
        return self._latents[-1] if self._latents else None

    def prefix_frames(self, n_history: int, stride: int = 1) -> torch.Tensor:
        """Real trajectory prefix [P, H, W, 3] uint8: the episode's first frame,
        then up to n_history frames spaced `stride` steps apart and ending at
        the newest frame (oldest first). Frames before the episode start are
        not repeated, so P can be smaller early in an episode."""
        if self.raw_history <= 0 or self._first_raw is None:
            raise RuntimeError("FrameBuffer was built without raw_history")
        need = (n_history - 1) * stride + 1
        if need > self.raw_history:
            raise ValueError(f"n_history={n_history}, stride={stride} needs raw_history >= {need}")
        raw = list(self._raw)
        picked = [raw[i] for i in range(len(raw) - 1, -1, -stride)][:n_history][::-1]
        frames = [self._first_raw, *picked]
        return torch.from_numpy(np.stack(frames))


# ---------------------------------------------------------------------------
# Knot layout
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class KnotLayout:
    """Map between the policy's action chunk and the world model's inputs.

    chunk_start: policy chunk index of the current env step t
        (n_obs_steps - 1 for lerobot's diffusion policy)
    action_offsets: env-step offsets (from t) of the world-model actions;
        the knots are chunk indices chunk_start + offset
    future_offsets: env-step offsets of the dreamed frames
    n_exec: actions executed from chunk_start before replanning
    """

    chunk_start: int
    action_offsets: list[int]
    future_offsets: list[int]
    n_exec: int

    @property
    def knot_indices(self) -> list[int]:
        return [self.chunk_start + a for a in self.action_offsets]

    @property
    def num_knots(self) -> int:
        return len(self.action_offsets)

    def window_mask(self, window: str) -> torch.Tensor:
        """Bool [num_knots]: knots that are optimized.

        executed: knots inside the executed window (offset < n_exec). A knot
            just past the window would reach the last executed action only
            through interpolation (weight <= 1/3 at skip 3); it is frozen at
            the policy's value so the executed change is fully attributable.
        all: every knot (legacy).
        """
        if window == "all":
            return torch.ones(self.num_knots, dtype=torch.bool)
        if window == "executed":
            mask = torch.tensor([a < self.n_exec for a in self.action_offsets], dtype=torch.bool)
            if not mask.any():
                raise ValueError(f"no knot inside the executed window: {self.action_offsets}, n_exec={self.n_exec}")
            return mask
        raise ValueError(f"unknown optimize_window {window!r}")

    def end_of_executed_frame(self) -> int:
        """Index of the first dreamed frame at or after t + n_exec (the state
        reached after executing the window); the last frame if none."""
        for i, off in enumerate(self.future_offsets):
            if off >= self.n_exec:
                return i
        return len(self.future_offsets) - 1

    def reward_frame_indices(self, mode: str, reward_frames: int = 1) -> list[int]:
        h = len(self.future_offsets)
        if mode == "last":
            return list(range(h - reward_frames, h))
        end = self.end_of_executed_frame()
        if mode == "end_of_executed":
            return [end]
        if mode == "mean_executed":
            idx = [i for i, off in enumerate(self.future_offsets) if off > 0 and i <= end]
            return idx or [end]
        raise ValueError(f"unknown reward_frame {mode!r}")

    def executed_slice(self) -> slice:
        return slice(self.chunk_start, self.chunk_start + self.n_exec)


def layout_from_config(
    config,
    n_obs_steps: int,
    n_action_steps: int,
    policy_horizon: int | None = None,
    num_knots: int | None = None,
    horizon_skip: int | None = None,
) -> KnotLayout:
    """Derive the knot layout from the checkpoint's PredictorConfig.

    num_knots / horizon_skip (old CLI args) are only checked against it.
    """
    from models.config import action_offsets, future_offsets

    h = config.horizon // config.horizon_skip
    if num_knots is not None and num_knots != h:
        raise ValueError(f"num_knots={num_knots} but checkpoint horizon // horizon_skip = {h}")
    if horizon_skip is not None and horizon_skip != config.horizon_skip:
        raise ValueError(f"horizon_skip={horizon_skip} but checkpoint horizon_skip = {config.horizon_skip}")
    layout = KnotLayout(
        chunk_start=n_obs_steps - 1,
        action_offsets=action_offsets(config),
        future_offsets=future_offsets(config),
        n_exec=n_action_steps,
    )
    assert layout.num_knots == h
    if policy_horizon is not None and layout.knot_indices[-1] >= policy_horizon:
        raise ValueError(f"knot {layout.knot_indices[-1]} beyond the policy horizon {policy_horizon}")
    return layout


# ---------------------------------------------------------------------------
# Dreamer
# ---------------------------------------------------------------------------


class Dreamer:
    """Scores candidate action knots by dreaming futures and estimating reward.

    The reward sees the whole dream plus a per-decision RewardContext (set with
    set_context()); `reward_frame_indices` is passed in the context as the
    frames the loop wants scored. Pixel rewards (needs_pixels) get the dream
    decoded by the world model's image decoder, without gradients.

    Video-conditioned world models (LIBERO, V-JEPA features) also need the
    video features of the real history frames. Call set_video_history() once
    per decision with the same [1, T_hist, 224, 224, 3] frames whose latents
    are passed to dream(); every dream of that decision (all candidates,
    gradient steps and fresh-noise draws) reuses them. Without video
    conditioning, set_video_history() is a no-op.
    """

    def __init__(
        self,
        predictor,
        reward,
        denoise_steps: int = 5,
        reward_frames: int = 1,
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        reward_frame_indices: list[int] | None = None,
        use_grad_checkpointing: bool = True,
    ):
        self.predictor = predictor
        self.reward = as_reward_model(reward, predictor)
        self.denoise_steps = denoise_steps
        self.reward_frames = reward_frames
        self.autocast_dtype = autocast_dtype
        self.use_grad_checkpointing = use_grad_checkpointing
        self.device = next(predictor.parameters()).device
        self.context = RewardContext()
        self.uses_video = bool(getattr(predictor, "_use_video_conditioning", False))
        self.video_features: torch.Tensor | None = None
        if self.reward.needs_pixels and not hasattr(predictor._image_encoder, "decode"):
            raise ValueError(
                f"{type(self.reward).__name__} needs pixels, but the world model's "
                f"{type(predictor._image_encoder).__name__} has no decoder"
            )
        h = predictor.config.horizon // predictor.config.horizon_skip
        # Default (legacy): the last `reward_frames` dreamed frames
        self.reward_frame_indices = (
            list(reward_frame_indices) if reward_frame_indices is not None
            else list(range(h - reward_frames, h))
        )
        # Probe-encode one frame to get the latent grid shape (encoder-agnostic:
        # SD-VAE gives 28x28x4, the CNN autoencoder 14x14x8)
        with torch.no_grad():
            probe = predictor.encode_history(
                torch.zeros(1, 1, 224, 224, 3, device=self.device)
            )
        self._noise_shape = (h, probe.shape[2], probe.shape[3])

    def sample_noise(self, n: int = 1) -> torch.Tensor:
        return torch.randn(n, *self._noise_shape, device=self.device)

    def encode_history(self, history_images: torch.Tensor) -> torch.Tensor:
        return self.predictor.encode_history(history_images.to(self.device))

    @torch.no_grad()
    def set_video_history(self, history_images: torch.Tensor | None) -> torch.Tensor | None:
        """Video features of this decision's real history frames ([1, T_hist,
        224, 224, 3] in [-1, 1], as FrameBuffer.history() returns them).

        Computed once and reused by every dream() until the next call; None
        clears them. A no-op (returns None) for world models without video
        conditioning.
        """
        if not self.uses_video or history_images is None:
            self.video_features = None
            return None
        self.video_features = self.predictor.encode_video_history(history_images.to(self.device))
        return self.video_features

    @torch.no_grad()
    def current_latent(self, frame_224: torch.Tensor) -> torch.Tensor:
        return self.reward.encode_current(frame_224)

    def set_context(self, ctx: RewardContext | None = None, **updates) -> None:
        """Replace the reward context, or update some of its fields."""
        base = ctx if ctx is not None else self.context
        self.context = dataclasses.replace(base, **updates) if updates else base

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """[B, h, N, C] latents -> [B, h, H, W, 3] uint8 frames."""
        img = self.predictor._image_encoder.decode(latents.float())
        return ((img.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)

    @torch.no_grad()
    def current_reward(self, frame_224: torch.Tensor) -> float:
        """Reward of a single real frame [224, 224, 3] in [-1, 1]."""
        lat = self.current_latent(frame_224)
        return self.score_latents(lat.view(1, 1, *lat.shape), frame_indices=[0])[0].item()

    def _autocast(self):
        return torch.autocast(
            self.device.type,
            dtype=self.autocast_dtype or torch.bfloat16,
            enabled=self.autocast_dtype is not None,
        )

    def dream(
        self,
        history_latents: torch.Tensor,
        model_actions: torch.Tensor,
        state_norm: torch.Tensor,
        noise: torch.Tensor,
        use_grad: bool = False,
    ) -> torch.Tensor:
        """Dreamed latents [B, h, N, C] for B candidate knot sets.

        noise: [1, h, N, C] shared across candidates (common random numbers)
            or [B, h, N, C] per candidate.
        """
        b = model_actions.shape[0]
        hist = history_latents.expand(b, -1, -1, -1)
        state = state_norm.expand(b, -1)
        action_mask = torch.ones_like(model_actions, dtype=torch.bool)
        state_mask = torch.ones_like(state, dtype=torch.bool)

        # Only video-conditioned world models take video features; the
        # predictor itself refuses a missing or an unexpected one
        video = {"video_features": self.video_features} if self.uses_video else {}

        ctx = torch.enable_grad() if use_grad else torch.no_grad()
        with ctx, self._autocast():
            return self.predictor.dream(
                image_history_latents=hist,
                actions=model_actions,
                state=state,
                action_mask=action_mask,
                state_mask=state_mask,
                denoise_steps=self.denoise_steps,
                noise=noise.expand(b, -1, -1, -1),
                use_grad_checkpointing=use_grad and self.use_grad_checkpointing,
                **video,
            )

    def score_latents(
        self, dreamed: torch.Tensor, frame_indices: list[int] | None = None
    ) -> torch.Tensor:
        """Reward of each dreamed future: [B, h, N, C] -> [B].

        frame_indices defaults to reward_frame_indices (the layout's scored
        frames); [0] scores dream frame 0, the current state.
        """
        idx = self.reward_frame_indices if frame_indices is None else frame_indices
        ctx = self.context.with_frames(idx)
        frames = self.decode(dreamed) if self.reward.needs_pixels else None
        return self.reward.score(dreamed, ctx, frames)

    def score(
        self,
        history_latents: torch.Tensor,
        model_actions: torch.Tensor,
        state_norm: torch.Tensor,
        noise: torch.Tensor,
        use_grad: bool = False,
    ) -> torch.Tensor:
        """Calibrated reward of the dreamed future for each candidate: [B]."""
        dreamed = self.dream(history_latents, model_actions, state_norm, noise, use_grad)
        return self.score_latents(dreamed)


# ---------------------------------------------------------------------------
# Refinement
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class RefineStats:
    triggered: bool
    n_iters: int
    r_before: float
    r_after: float
    accepted: bool
    wall_clock_s: float
    r_now: float | None = None
    # Added after the review; absent from older episode JSONs
    env_step: int | None = None
    condition: str | None = None
    r_after_insample: float | None = None
    r_before_fresh: float | None = None
    accept_diff_mean: float | None = None
    accept_diff_se: float | None = None
    r_now_source: str | None = None
    dream_gap_rms: float | None = None
    dream_gap_cos: float | None = None
    vetoed: bool = False
    grad_norms: list | None = None
    knot_delta_absmax: float | None = None
    knot_deltas: list | None = None  # [num_knots][action_dim] model units
    exec_delta_norm: float | None = None  # env units, executed slice
    nonexec_delta_norm: float | None = None  # env units, rest of the chunk
    best_iterate: int | None = None
    candidate_index: int | None = None
    realized: dict | None = None


@dataclasses.dataclass
class RefineConfig:
    theta: float = 0.8
    trigger: str = "stagnation"
    delta: float = 0.0
    max_delta: float = 0.06
    accept_margin: float = 0.0
    env_low: float = 0.0
    env_high: float = 512.0
    # 1.2 execution-window alignment
    optimize_window: str = "executed"
    # 1.3 step rule
    optimizer: str = "sgd_normalized"
    K: int = 5
    lr: float = 0.02
    # 1.4 fresh-noise acceptance (0 = legacy in-sample acceptance)
    accept_noise_draws: int = 4
    accept_se_mult: float = 2.0
    # 1.5 trigger domain
    r_now_source: str = "dream0"
    max_dream_gap: float | None = None
    # best-of-N (Gaussian) and random-perturbation control
    n_candidates: int = 16
    sigma: float = 0.05
    random_accept_prob: float = 0.5
    random_deltas: list | None = None  # logged knot deltas to draw magnitudes from
    # null_refine: run everything, never accept
    never_accept: bool = False

    @classmethod
    def legacy(cls, **kw) -> RefineConfig:
        base = {
            "optimize_window": "all",
            "optimizer": "adam",
            "accept_noise_draws": 0,
            "r_now_source": "real",
        }
        base.update(kw)
        return cls(**base)


def _should_refine(
    r0: float, theta: float, trigger: str, r_now: float | None, delta: float
) -> bool:
    """Refinement trigger.

    absolute:   dreamed future reward below theta (Algorithm 1 as written).
    relative:   dreamed future shows insufficient progress over the current
                state (r_future - r_now < delta).
    stagnation: both, predicted to stagnate AND below an acceptable level.
        Avoids perturbing chunks early in an episode (progress underway, low
        absolute reward) and during settled high-coverage plateaus (stagnant
        but acceptable); intervenes only at genuine stuck states.
    """
    if trigger == "absolute":
        return r0 < theta
    if r_now is None:
        raise ValueError(f"{trigger} trigger requires r_now")
    if trigger == "relative":
        return (r0 - r_now) < delta
    return (r0 < theta) and ((r0 - r_now) < delta)


def _apply_knot_deltas(
    chunk_env: torch.Tensor,
    knot_indices: list[int],
    deltas_env: torch.Tensor,
    env_low: float,
    env_high: float,
) -> torch.Tensor:
    """Spread knot deltas over the whole chunk by linear interpolation.

    np.interp extrapolates flat outside the knot range, so leading/trailing
    actions shift with the nearest knot, which keeps the executed chunk smooth.
    """
    t = chunk_env.shape[0]
    xs = np.arange(t)
    deltas = deltas_env.detach().cpu().numpy()
    interp = np.stack(
        [np.interp(xs, knot_indices, deltas[:, d]) for d in range(deltas.shape[1])],
        axis=1,
    )
    refined = chunk_env + torch.from_numpy(interp).to(chunk_env)
    return refined.clamp(env_low, env_high)


def project_knots(
    knots: torch.Tensor, knots0: torch.Tensor, max_delta: float, mask: torch.Tensor
) -> torch.Tensor:
    """Trust region (per-dim box of max_delta around knots0), the [-1, 1] box,
    and frozen knots reset to the policy's values."""
    out = knots0 + (knots - knots0).clamp(-max_delta, max_delta)
    out = out.clamp(-1.0, 1.0)
    m = mask.to(out.device)[:, None]
    return torch.where(m, out, knots0)


def gradient_ascent(
    dreamer: Dreamer,
    history_latents: torch.Tensor,
    knots0: torch.Tensor,
    state_norm: torch.Tensor,
    noise: torch.Tensor,
    mask: torch.Tensor,
    cfg: RefineConfig,
) -> tuple[torch.Tensor, float, list[float], int]:
    """Run the step rule; returns (chosen knots, in-sample reward, grad norms, best iterate).

    adam (legacy): K Adam steps, trust-region clamp, keep the last iterate.
    sgd_normalized: K steps of size lr along g / ||g|| (restricted to the
        optimized knots), projected onto the trust region; all iterates and
        the start point are scored in one batched forward with the same
        noise and the best one is kept (iterate 0 = the policy's knots).
    """
    grad_norms: list[float] = []
    if cfg.optimizer == "adam":
        knots = knots0.clone().requires_grad_(True)
        optimizer = torch.optim.Adam([knots], lr=cfg.lr)
        for _ in range(cfg.K):
            optimizer.zero_grad()
            r = dreamer.score(history_latents, knots.unsqueeze(0), state_norm, noise, use_grad=True)[0]
            (-r).backward()
            if not bool(mask.all()):
                knots.grad[~mask.to(knots.device)] = 0.0
            grad_norms.append(float(knots.grad.norm()))
            optimizer.step()
            with torch.no_grad():
                knots.data = knots0 + (knots.data - knots0).clamp(-cfg.max_delta, cfg.max_delta)
                knots.clamp_(-1.0, 1.0)
        with torch.no_grad():
            r1 = dreamer.score(history_latents, knots.unsqueeze(0), state_norm, noise)[0].item()
        return knots.detach(), r1, grad_norms, cfg.K

    if cfg.optimizer != "sgd_normalized":
        raise ValueError(f"unknown optimizer {cfg.optimizer!r}")

    m = mask.to(knots0.device)[:, None].to(knots0.dtype)
    knots = knots0.clone()
    iterates = [knots0]
    for _ in range(cfg.K):
        x = knots.detach().requires_grad_(True)
        r = dreamer.score(history_latents, x.unsqueeze(0), state_norm, noise, use_grad=True)[0]
        (g,) = torch.autograd.grad(r, x)
        g = g.float() * m
        gn = float(g.norm())
        grad_norms.append(gn)
        if not math.isfinite(gn) or gn == 0.0:
            break
        with torch.no_grad():
            knots = project_knots(knots + cfg.lr * g / gn, knots0, cfg.max_delta, mask)
        iterates.append(knots)
    cands = torch.stack(iterates)
    with torch.no_grad():
        rewards = dreamer.score(history_latents, cands, state_norm, noise)
    best = int(rewards.argmax().item())
    return cands[best], rewards[best].item(), grad_norms, best


def fresh_noise_compare(
    dreamer: Dreamer,
    history_latents: torch.Tensor,
    state_norm: torch.Tensor,
    knots_a: torch.Tensor,
    knots_b: torch.Tensor,
    n_draws: int,
) -> tuple[float, float, float, float]:
    """Score knots_a and knots_b on n_draws fresh noise samples (paired, one batch).

    Returns (mean r_a, mean r_b, mean(r_b - r_a), standard error of the difference).
    """
    noise = dreamer.sample_noise(n_draws)
    cands = torch.cat([knots_a.unsqueeze(0).expand(n_draws, -1, -1),
                       knots_b.unsqueeze(0).expand(n_draws, -1, -1)])
    with torch.no_grad():
        r = dreamer.score(history_latents, cands, state_norm, torch.cat([noise, noise])).float()
    ra, rb = r[:n_draws], r[n_draws:]
    d = rb - ra
    se = float(d.std(unbiased=True) / math.sqrt(n_draws)) if n_draws > 1 else 0.0
    return float(ra.mean()), float(rb.mean()), float(d.mean()), se


def accept_decision(diff_mean: float, diff_se: float, margin: float, se_mult: float) -> bool:
    """Fresh-noise acceptance: mean gain above the margin and above se_mult standard errors."""
    return diff_mean > margin and diff_mean > se_mult * diff_se


def _delta_split_norms(refined: torch.Tensor, original: torch.Tensor, layout: KnotLayout | None):
    if layout is None:
        return None, None
    d = (refined - original).float()
    sl = layout.executed_slice()
    mask = torch.zeros(d.shape[0], dtype=torch.bool)
    mask[sl] = True
    return float(d[mask].norm()), float(d[~mask].norm())


def refine(
    condition: str,
    chunk_env: torch.Tensor,
    dreamer: Dreamer,
    mapper: ActionSpaceMapper,
    history_latents: torch.Tensor,
    state_env: torch.Tensor,
    layout: KnotLayout,
    cfg: RefineConfig,
    r_now_real: float | None = None,
    current_latent: torch.Tensor | None = None,
    sample_policy_chunks: Callable[[int], list[torch.Tensor]] | None = None,
    oracle_scores: Callable[[list[torch.Tensor]], list[float]] | None = None,
) -> tuple[torch.Tensor, RefineStats]:
    """One refinement decision.

    Conditions (all share the trigger computed from the original chunk's dream):
        refine            gradient refinement (Algorithm 1)
        best_of_n         Gaussian knot perturbations, best by dreamed reward
        null_refine       gradient refinement that is never accepted
        random_perturb    random-sign knot deltas at the trust-region size (or
                          magnitudes drawn from logged deltas), accepted with
                          probability random_accept_prob
        resample          resample the policy with fresh noise
        policy_best_of_n  N policy samples, best by dreamed reward
        oracle_best_of_n  same candidates, best by simulator coverage

    Args:
        chunk_env: [T, A] full policy chunk in env units
        state_env: [S] agent state in env units
        r_now_real: reward of the real current frame (r_now_source="real")
        current_latent: latent [N, C] of the real current frame, for the
            dream-versus-real gap check
        sample_policy_chunks: n -> list of n fresh policy chunks (env units)
        oracle_scores: list of chunks -> true coverage after executing each
    """
    t0 = time.perf_counter()
    if condition in ("refine", "null_refine") and not dreamer.reward.differentiable:
        raise ValueError(
            f"{type(dreamer.reward).__name__} is not differentiable; use a best-of-N condition"
        )
    if current_latent is not None:
        dreamer.set_context(current_latent=current_latent)
    knot_indices = layout.knot_indices
    noise = dreamer.sample_noise()
    state_norm = mapper.env_to_model_state(state_env).unsqueeze(0)
    knots0 = mapper.env_to_model_action(chunk_env[knot_indices])  # [h, A]
    mask = layout.window_mask(cfg.optimize_window)

    with torch.no_grad():
        dreamed0 = dreamer.dream(history_latents, knots0.unsqueeze(0), state_norm, noise)
        r0 = dreamer.score_latents(dreamed0)[0].item()
        gap_rms = gap_cos = None
        if current_latent is not None:
            d0 = dreamed0[0, 0].float()
            cur = current_latent.float().to(d0.device)
            gap_rms = float((d0 - cur).pow(2).mean().sqrt())
            gap_cos = float(F.cosine_similarity(d0.flatten(), cur.flatten(), dim=0))
        if cfg.r_now_source == "dream0":
            r_now = dreamer.score_latents(dreamed0, frame_indices=[0]).float()[0].item()
        elif cfg.r_now_source == "real":
            r_now = r_now_real
        else:
            raise ValueError(f"unknown r_now_source {cfg.r_now_source!r}")

    base = {"r_now": r_now, "r_now_source": cfg.r_now_source, "condition": condition,
            "dream_gap_rms": gap_rms, "dream_gap_cos": gap_cos}

    vetoed = (cfg.max_dream_gap is not None and gap_rms is not None and gap_rms > cfg.max_dream_gap)
    if vetoed or not _should_refine(r0, cfg.theta, cfg.trigger, r_now, cfg.delta):
        return chunk_env, RefineStats(False, 0, r0, r0, False, time.perf_counter() - t0,
                                      vetoed=vetoed, **base)

    extra: dict = {}
    m_f = mask.to(knots0.device)[:, None].to(knots0.dtype)
    cand_knots: torch.Tensor | None = None  # chosen knot set (model units)
    cand_chunk: torch.Tensor | None = None  # chosen full chunk (env units) if not knot-based
    r_insample = r0
    n_iters = 0
    always_accept = False
    accept_prob: float | None = None
    oracle_gain: float | None = None

    if condition in ("refine", "null_refine"):
        cand_knots, r_insample, grad_norms, best_it = gradient_ascent(
            dreamer, history_latents, knots0, state_norm, noise, mask, cfg
        )
        n_iters = cfg.K
        extra.update(grad_norms=grad_norms, best_iterate=best_it)
    elif condition == "best_of_n":
        deltas = (cfg.sigma * torch.randn(
            cfg.n_candidates, *knots0.shape, device=knots0.device
        )).clamp(-cfg.max_delta, cfg.max_delta) * m_f
        candidates = torch.cat(
            [knots0.unsqueeze(0), (knots0.unsqueeze(0) + deltas).clamp(-1.0, 1.0)], dim=0
        )
        with torch.no_grad():
            rewards = dreamer.score(history_latents, candidates, state_norm, noise)
        best = int(rewards.argmax().item())
        cand_knots, r_insample = candidates[best], rewards[best].item()
        n_iters = cfg.n_candidates
        extra["candidate_index"] = best
    elif condition == "random_perturb":
        if cfg.random_deltas:
            pick = int(torch.randint(len(cfg.random_deltas), (1,)).item())
            mag = torch.as_tensor(cfg.random_deltas[pick], dtype=knots0.dtype,
                                  device=knots0.device).abs().reshape(knots0.shape)
        else:
            mag = torch.full_like(knots0, cfg.max_delta)
        signs = torch.randint(0, 2, knots0.shape, device=knots0.device).to(knots0.dtype) * 2 - 1
        cand_knots = project_knots(knots0 + signs * mag * m_f, knots0, cfg.max_delta, mask)
        with torch.no_grad():
            r_insample = dreamer.score(history_latents, cand_knots.unsqueeze(0), state_norm, noise)[0].item()
        accept_prob = cfg.random_accept_prob
    elif condition in ("resample", "policy_best_of_n", "oracle_best_of_n"):
        if sample_policy_chunks is None:
            raise ValueError(f"{condition} needs sample_policy_chunks")
        n = 1 if condition == "resample" else cfg.n_candidates
        chunks = [chunk_env, *[c.to(chunk_env) for c in sample_policy_chunks(n)]]
        cand_k = torch.stack([mapper.env_to_model_action(c[knot_indices]) for c in chunks])
        with torch.no_grad():
            rewards = dreamer.score(history_latents, cand_k, state_norm, noise)
        if condition == "resample":
            best = 1
            always_accept = True
        elif condition == "policy_best_of_n":
            best = int(rewards.argmax().item())
        else:
            if oracle_scores is None:
                raise ValueError("oracle_best_of_n needs oracle_scores")
            cov = oracle_scores(chunks)
            best = int(np.argmax(cov))
            oracle_gain = float(cov[best] - cov[0])
            extra["realized"] = {"oracle_coverage": [float(c) for c in cov]}
        cand_chunk, cand_knots = chunks[best], cand_k[best]
        r_insample = rewards[best].item()
        n_iters = n
        extra["candidate_index"] = best
    else:
        raise ValueError(f"unknown condition {condition!r}")

    # --- acceptance -------------------------------------------------------
    is_original = bool(torch.equal(cand_knots, knots0)) if cand_chunk is None else extra.get("candidate_index") == 0
    r_after = r_insample
    r_before_fresh = diff_mean = diff_se = None
    if cfg.accept_noise_draws > 0 and not is_original:
        r_before_fresh, r_after, diff_mean, diff_se = fresh_noise_compare(
            dreamer, history_latents, state_norm, knots0, cand_knots, cfg.accept_noise_draws
        )
    if is_original:
        accepted = False
    elif always_accept:
        accepted = True
    elif accept_prob is not None:
        accepted = bool(torch.rand(()).item() < accept_prob)
    elif oracle_gain is not None:
        accepted = oracle_gain > 0.0
    elif cfg.accept_noise_draws > 0:
        accepted = accept_decision(diff_mean, diff_se, cfg.accept_margin, cfg.accept_se_mult)
    else:
        # Legacy: in-sample margin over the same-noise r0
        accepted = r_insample > r0 + cfg.accept_margin
    if cfg.never_accept or condition == "null_refine":
        accepted = False

    if cand_chunk is not None:
        proposal = cand_chunk.clamp(cfg.env_low, cfg.env_high)
    else:
        deltas_env = mapper.model_to_env_action(cand_knots.detach()) - mapper.model_to_env_action(knots0)
        proposal = _apply_knot_deltas(chunk_env, knot_indices, deltas_env, cfg.env_low, cfg.env_high)
    exec_n, nonexec_n = _delta_split_norms(proposal, chunk_env, layout)
    kd = (cand_knots.detach() - knots0).float()
    refined = proposal if accepted else chunk_env

    stats = RefineStats(
        True, n_iters, r0, r_after, accepted, time.perf_counter() - t0,
        r_after_insample=r_insample, r_before_fresh=r_before_fresh,
        accept_diff_mean=diff_mean, accept_diff_se=diff_se,
        knot_delta_absmax=float(kd.abs().max()), knot_deltas=kd.cpu().tolist(),
        exec_delta_norm=exec_n, nonexec_delta_norm=nonexec_n,
        **base, **extra,
    )
    return refined, stats


def legacy_layout(knot_indices: list[int], n_exec: int | None = None) -> KnotLayout:
    """Layout for callers that pass explicit chunk knot indices (old API)."""
    start = knot_indices[0]
    offs = [k - start for k in knot_indices]
    return KnotLayout(start, offs, offs, n_exec if n_exec is not None else offs[-1] + 1)


def refine_gradient(
    chunk_env: torch.Tensor,
    dreamer: Dreamer,
    mapper: ActionSpaceMapper,
    history_latents: torch.Tensor,
    state_env: torch.Tensor,
    knot_indices: list[int],
    theta: float,
    K: int,
    lr: float,
    trigger: str = "stagnation",
    r_now: float | None = None,
    delta: float = 0.0,
    max_delta: float = 0.06,
    accept_margin: float = 0.0,
    env_low: float = 0.0,
    env_high: float = 512.0,
    layout: KnotLayout | None = None,
    cfg: RefineConfig | None = None,
) -> tuple[torch.Tensor, RefineStats]:
    """Algorithm 1 (old API). Without `cfg` this reproduces the legacy rule."""
    if cfg is None:
        cfg = RefineConfig.legacy(theta=theta, K=K, lr=lr, trigger=trigger, delta=delta,
                                  max_delta=max_delta, accept_margin=accept_margin,
                                  env_low=env_low, env_high=env_high)
    layout = layout or legacy_layout(knot_indices)
    return refine("refine", chunk_env, dreamer, mapper, history_latents, state_env, layout, cfg,
                  r_now_real=r_now)


def refine_best_of_n(
    chunk_env: torch.Tensor,
    dreamer: Dreamer,
    mapper: ActionSpaceMapper,
    history_latents: torch.Tensor,
    state_env: torch.Tensor,
    knot_indices: list[int],
    theta: float,
    n_candidates: int,
    sigma: float,
    trigger: str = "stagnation",
    r_now: float | None = None,
    delta: float = 0.0,
    max_delta: float = 0.06,
    accept_margin: float = 0.0,
    env_low: float = 0.0,
    env_high: float = 512.0,
    layout: KnotLayout | None = None,
    cfg: RefineConfig | None = None,
) -> tuple[torch.Tensor, RefineStats]:
    """Sampling ablation (old API). Without `cfg` this reproduces the legacy rule."""
    if cfg is None:
        cfg = RefineConfig.legacy(theta=theta, n_candidates=n_candidates, sigma=sigma,
                                  trigger=trigger, delta=delta, max_delta=max_delta,
                                  accept_margin=accept_margin, env_low=env_low, env_high=env_high)
    layout = layout or legacy_layout(knot_indices)
    return refine("best_of_n", chunk_env, dreamer, mapper, history_latents, state_env, layout, cfg,
                  r_now_real=r_now)
