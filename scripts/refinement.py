"""
Planning-and-refinement machinery (Algorithm 1) for closed-loop evaluation.

Pieces:
- ActionSpaceMapper: env action/state units <-> world-model normalized [-1, 1]
  (faithful replica of data/utils.py Observation._normalize and its inverse)
- FrameBuffer: rolling buffer of env frames providing the world model's
  history window at the training-time offsets {-15, -12, -9, -6, -3}
- Dreamer: predictor + LatentReward wrapper scoring candidate action knots
- refine_gradient: Algorithm 1 — if dreamed reward < theta, K gradient ascent
  steps on the action knots through the differentiable dream
- refine_best_of_n: sampling ablation — perturb knots N times, batched dream,
  pick the highest-reward candidate
"""

import dataclasses
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.utils import NormStat  # noqa: E402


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
    """

    def __init__(self, history_offsets: tuple[int, ...], device: torch.device):
        self.offsets = sorted(history_offsets)  # e.g. (-15, -12, -9, -6, -3)
        self.maxlen = -self.offsets[0] + 1
        self.device = device
        self._frames: deque[torch.Tensor] = deque(maxlen=self.maxlen)

    @staticmethod
    def preprocess(frame_hwc_uint8: np.ndarray) -> torch.Tensor:
        """[H, W, 3] uint8 -> [224, 224, 3] float32 in [-1, 1] (loader pipeline)."""
        x = torch.from_numpy(np.ascontiguousarray(frame_hwc_uint8)).float()
        x = x.permute(2, 0, 1).unsqueeze(0)  # [1, 3, H, W]
        if x.shape[-2:] != (224, 224):
            x = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False)
        x = x.squeeze(0).permute(1, 2, 0)  # [224, 224, 3]
        return x / 255.0 * 2.0 - 1.0

    def reset(self, frame_hwc_uint8: np.ndarray) -> None:
        self._frames.clear()
        first = self.preprocess(frame_hwc_uint8).to(self.device)
        for _ in range(self.maxlen):
            self._frames.append(first)

    def push(self, frame_hwc_uint8: np.ndarray) -> None:
        self._frames.append(self.preprocess(frame_hwc_uint8).to(self.device))

    def history(self) -> torch.Tensor:
        """[1, len(offsets), 224, 224, 3]; offset 0 = newest frame."""
        frames = [self._frames[len(self._frames) - 1 + off] for off in self.offsets]
        return torch.stack(frames).unsqueeze(0)

    def current(self) -> torch.Tensor:
        """Newest frame [224, 224, 3]."""
        return self._frames[-1]


@dataclasses.dataclass
class RefineStats:
    triggered: bool
    n_iters: int
    r_before: float
    r_after: float
    accepted: bool
    wall_clock_s: float
    r_now: float | None = None


def _should_refine(
    r0: float, theta: float, trigger: str, r_now: float | None, delta: float
) -> bool:
    """Refinement trigger.

    absolute:   dreamed future reward below θ (Algorithm 1 as written).
    relative:   dreamed future shows insufficient progress over the current
                state (r_future - r_now < δ).
    stagnation: both — predicted to stagnate AND below an acceptable level.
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


class Dreamer:
    """Scores candidate action knots by dreaming futures and estimating reward."""

    def __init__(
        self,
        predictor,
        reward,
        denoise_steps: int = 5,
        reward_frames: int = 1,
        autocast_dtype: torch.dtype = torch.bfloat16,
    ):
        self.predictor = predictor
        self.reward = reward
        self.denoise_steps = denoise_steps
        self.reward_frames = reward_frames
        self.autocast_dtype = autocast_dtype
        self.device = next(predictor.parameters()).device
        h = predictor.config.horizon // predictor.config.horizon_skip
        # Probe-encode one frame to get the latent grid shape (encoder-agnostic:
        # SD-VAE gives 28x28x4, the CNN autoencoder 14x14x8)
        with torch.no_grad():
            probe = predictor.encode_history(
                torch.zeros(1, 1, 224, 224, 3, device=self.device)
            )
        self._noise_shape = (1, h, probe.shape[2], probe.shape[3])

    def sample_noise(self) -> torch.Tensor:
        return torch.randn(*self._noise_shape, device=self.device)

    def encode_history(self, history_images: torch.Tensor) -> torch.Tensor:
        return self.predictor.encode_history(history_images.to(self.device))

    @torch.no_grad()
    def current_reward(self, frame_224: torch.Tensor) -> float:
        """Calibrated reward of a single real frame [224, 224, 3] in [-1, 1]."""
        latents = self.predictor.encode_history(
            frame_224.to(self.device).view(1, 1, 224, 224, 3)
        )
        return self.reward.calibrated(latents[0, 0]).item()

    def score(
        self,
        history_latents: torch.Tensor,
        model_actions: torch.Tensor,
        state_norm: torch.Tensor,
        noise: torch.Tensor,
        use_grad: bool = False,
    ) -> torch.Tensor:
        """Calibrated reward of the dreamed future for each candidate.

        Args:
            history_latents: [1, h, N, C] (expanded to the candidate batch)
            model_actions: [B, h, action_dim] in [-1, 1]
            state_norm: [1, state_dim] in [-1, 1]
            noise: [1, h, N, C] shared initial noise (fixed per chunk so
                before/after rewards are comparable)
            use_grad: enable autograd through the dream (gradient refinement)

        Returns:
            rewards: [B]
        """
        b = model_actions.shape[0]
        hist = history_latents.expand(b, -1, -1, -1)
        state = state_norm.expand(b, -1)
        action_mask = torch.ones_like(model_actions, dtype=torch.bool)
        state_mask = torch.ones_like(state, dtype=torch.bool)

        ctx = torch.enable_grad() if use_grad else torch.no_grad()
        with ctx, torch.autocast("cuda", dtype=self.autocast_dtype):
            dreamed = self.predictor.dream(
                image_history_latents=hist,
                actions=model_actions,
                state=state,
                action_mask=action_mask,
                state_mask=state_mask,
                denoise_steps=self.denoise_steps,
                noise=noise.expand(b, -1, -1, -1),
                use_grad_checkpointing=use_grad,
            )
        rewards = self.reward.calibrated(dreamed[:, -self.reward_frames :])
        return rewards.mean(dim=-1)


def _apply_knot_deltas(
    chunk_env: torch.Tensor,
    knot_indices: list[int],
    deltas_env: torch.Tensor,
    env_low: float,
    env_high: float,
) -> torch.Tensor:
    """Spread knot deltas over the whole chunk by linear interpolation.

    np.interp extrapolates flat outside the knot range, so leading/trailing
    actions shift with the nearest knot — keeps the executed chunk smooth.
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
) -> tuple[torch.Tensor, RefineStats]:
    """Algorithm 1: dream, estimate reward, gradient-ascend the action knots.

    Args:
        chunk_env: [T, 2] full action chunk in env units
        state_env: [2] agent_pos in env units
        knot_indices: chunk indices the world model is conditioned on
        max_delta: trust region — per-dim knot deviation cap in model-normalized
            units (0.06 ≈ 15 px) so refined chunks stay near the policy manifold

    Returns:
        (refined chunk [T, 2] in env units, stats)
    """
    t0 = time.perf_counter()
    noise = dreamer.sample_noise()
    state_norm = mapper.env_to_model_state(state_env).unsqueeze(0)

    knots0 = mapper.env_to_model_action(chunk_env[knot_indices])  # [h, 2]
    with torch.no_grad():
        r0 = dreamer.score(history_latents, knots0.unsqueeze(0), state_norm, noise)[0].item()

    if not _should_refine(r0, theta, trigger, r_now, delta):
        return chunk_env, RefineStats(False, 0, r0, r0, False, time.perf_counter() - t0, r_now)

    knots = knots0.clone().requires_grad_(True)
    optimizer = torch.optim.Adam([knots], lr=lr)
    for _ in range(K):
        optimizer.zero_grad()
        r = dreamer.score(history_latents, knots.unsqueeze(0), state_norm, noise, use_grad=True)[0]
        (-r).backward()
        optimizer.step()
        with torch.no_grad():
            knots.data = knots0 + (knots.data - knots0).clamp(-max_delta, max_delta)
            knots.clamp_(-1.0, 1.0)

    with torch.no_grad():
        r1 = dreamer.score(history_latents, knots.unsqueeze(0), state_norm, noise)[0].item()

    # Margin above the reward estimator's noise floor — keep the policy's own
    # chunk unless the dream predicts a meaningful improvement
    accepted = r1 > r0 + accept_margin
    if accepted:
        deltas_env = mapper.model_to_env_action(knots.detach()) - mapper.model_to_env_action(knots0)
        refined = _apply_knot_deltas(chunk_env, knot_indices, deltas_env, env_low, env_high)
    else:
        refined = chunk_env
    return refined, RefineStats(True, K, r0, r1, accepted, time.perf_counter() - t0, r_now)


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
) -> tuple[torch.Tensor, RefineStats]:
    """Sampling ablation: original + N Gaussian-perturbed knot sets, pick best."""
    t0 = time.perf_counter()
    noise = dreamer.sample_noise()
    state_norm = mapper.env_to_model_state(state_env).unsqueeze(0)

    knots0 = mapper.env_to_model_action(chunk_env[knot_indices])  # [h, 2]
    with torch.no_grad():
        r0 = dreamer.score(history_latents, knots0.unsqueeze(0), state_norm, noise)[0].item()

    if not _should_refine(r0, theta, trigger, r_now, delta):
        return chunk_env, RefineStats(False, 0, r0, r0, False, time.perf_counter() - t0, r_now)

    deltas = (sigma * torch.randn(
        n_candidates, *knots0.shape, device=knots0.device
    )).clamp(-max_delta, max_delta)
    candidates = torch.cat(
        [knots0.unsqueeze(0), (knots0.unsqueeze(0) + deltas).clamp(-1.0, 1.0)], dim=0
    )
    with torch.no_grad():
        rewards = dreamer.score(history_latents, candidates, state_norm, noise)

    best = int(rewards.argmax().item())
    r1 = rewards[best].item()
    accepted = best != 0 and r1 > rewards[0].item() + accept_margin
    if accepted:
        deltas_env = mapper.model_to_env_action(candidates[best]) - mapper.model_to_env_action(knots0)
        refined = _apply_knot_deltas(chunk_env, knot_indices, deltas_env, env_low, env_high)
    else:
        refined = chunk_env
    return refined, RefineStats(True, n_candidates, r0, r1, accepted, time.perf_counter() - t0, r_now)
