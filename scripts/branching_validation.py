"""
Branching validation harness (review/REWARD_IMPL_PLAN.md Phase 2, gates T0 to T4).

Two jobs:
1. `generate`: build the branched-candidate dataset. Baseline-policy rollouts
   on dedicated seeds (9400+) give anchor states, stratified by episode phase
   and including failed episodes. From each anchor N = 16 candidate chunks
   are executed in the simulator (ground truth G_short, G_out) and dreamed by
   the world model with the exact closed-loop Dreamer (D noise draws). The
   result is the measuring set for every reward and the ranking training
   data for the latent value head.
2. `evaluate`: score the dataset with one RewardModel and write the gate
   table (markdown + JSON), with bootstrap CIs over anchors.

Candidates per anchor (ids 0..15):
    0      policy_default  the chunk the baseline policy executed at t
    1-7    policy          more policy samples (fresh diffusion noise)
    8-13   perturb         Gaussian knot perturbations of the default chunk,
                           exactly as best_of_n in scripts/refinement.py
    14     hold            hold the current agent position
    15     reverse         the default chunk mirrored about the agent
    16+    policy_sweep    extra policy samples, test anchors only, for the
                           best-of-N sweep up to N = 32 (not in T1/T2)

Ground truth per candidate:
    G_short       coverage at the end of the executed window (t + n_exec)
    G_short_h12   coverage at t + 12 (the candidate's own later actions)
    G_out         after the executed window the baseline policy continues to
                  the end of the episode, M = 3 times; G_out is the mean of
                  envs.branching.outcome_value (success ranks above failure,
                  faster success higher, failures by max coverage). Success
                  rate, final / max coverage and the RECAP steps value are
                  stored too.

Output layout (out_dir):
    meta.json                  config, layout, schema version, provenance
    episodes/ep_<seed>.npz     baseline rollouts (actions, coverage, chunks)
    episodes.npz               per-episode success + first / final latents (T0)
    anchors.parquet            anchor table (id, seed, t, phase, split)
    rows/anchor_<id>.parquet   one row per candidate (envs.branching.BranchRecord)
    latents/anchor_<id>.npz    latent cache: history, current, real, dream,
                               re-encoded latents, real frames, knots, prefix
    candidates.parquet         all rows (written when every anchor is done)
    reports/<reward>.{json,md} gate tables

Usage:
    python scripts/branching_validation.py generate --out_dir eval_output/branching/pusht \\
        --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt
    python scripts/branching_validation.py evaluate --out_dir eval_output/branching/pusht \\
        --reward global_latent --embeddings_dir embeddings/pusht_env_384_32 --gradient_refine --probes 20

See review/BRANCHING_HARNESS.md for the full commands, sharding and the
compute estimate.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import math
import sys
import time
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.branching import (  # noqa: E402
    SCHEMA_NOTE,
    SCHEMA_VERSION,
    BatchPolicy,
    Brancher,
    BranchRecord,
    Snapshot,
    outcome_value,
    split_by_seed,
    steps_value,
)
from models.config import history_offsets as config_history_offsets  # noqa: E402
from reward import metrics as M  # noqa: E402
from reward.base import RewardContext, RewardModel  # noqa: E402
from scripts.refinement import (  # noqa: E402
    ActionSpaceMapper,
    Dreamer,
    FrameBuffer,
    KnotLayout,
    RefineConfig,
    _apply_knot_deltas,
    fresh_noise_compare,
    gradient_ascent,
    layout_from_config,
)

PHASES = ("early", "middle", "late")
CORE_SOURCES = ("policy_default", "policy", "perturb", "hold", "reverse")
SWEEP_SOURCES = ("policy_default", "policy", "policy_sweep")


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class HarnessConfig:
    seed_base: int = 9400
    num_episodes: int = 80
    num_anchors: int = 200
    n_policy: int = 7  # policy samples besides the default chunk
    n_perturb: int = 6
    sigma: float = 0.05  # knot perturbation std (model units), as closed_loop_eval --sigma
    max_delta_px: float = 15.0  # trust region, as closed_loop_eval --max_delta_px
    short_horizon: int = 12
    continuations: int = 3  # M
    noise_draws: int = 4  # D
    denoise_steps: int = 5
    max_steps: int = 300
    sweep_extra: int = 24  # extra policy samples on test anchors (N sweep to 32)
    reward_frame: str = "end_of_executed"
    episode_batch: int = 20
    continuation_batch: int = 128
    split_fractions: tuple[float, float, float] = (0.7, 0.15, 0.15)
    rng_seed: int = 0
    env_low: float = 0.0
    env_high: float = 512.0
    latent_dtype: str = "float32"
    env: str = "pusht"  # "pusht" or "libero"
    max_delta_model: float | None = None  # trust region in model units (LIBERO); None: max_delta_px
    # Env steps after the anchor at which each continuation's dense truth is
    # stored (dense_long), for scripts/long_horizon_ceiling.py
    long_offsets: tuple[int, ...] = (15, 30, 45, 60, 90, 120)

    @property
    def max_delta(self) -> float:
        if self.max_delta_model is not None:
            return self.max_delta_model
        return self.max_delta_px / 256.0  # env px -> normalized units (build_refine_config)


# ---------------------------------------------------------------------------
# Policy adapter (lerobot diffusion policy, batched)
# ---------------------------------------------------------------------------


class LerobotBatchPolicy:
    """envs.branching.BatchPolicy over lerobot's DiffusionPolicy.

    Mirrors the closed loop (scripts/closed_loop_eval.run_episode and
    generate_chunks) for a batch of envs: the same preprocessing, observation
    queues, global conditioning and conditional_sample with a dedicated
    generator, then unnormalization of the full chunk. Uses the same private
    lerobot API as the closed loop, so it moves with the lerobot upgrade.
    """

    def __init__(self, policy, preprocessor, postprocessor, device: str | torch.device):
        self.policy, self.pre, self.post = policy, preprocessor, postprocessor
        self.device = torch.device(device)
        c = policy.config
        self.n_obs_steps = c.n_obs_steps
        self.n_action_steps = c.n_action_steps
        self.horizon = c.horizon
        self.chunk_start = c.n_obs_steps - 1
        self.generator: torch.Generator | None = None

    def reset(self, batch_size: int, seed: int) -> None:
        self.policy.reset()
        self.generator = torch.Generator(device=self.device)
        self.generator.manual_seed(int(seed))

    def observe(self, obs: dict[str, np.ndarray]) -> None:
        from lerobot.envs.utils import preprocess_observation
        from lerobot.policies.utils import populate_queues
        from lerobot.utils.constants import OBS_IMAGES

        batch = preprocess_observation({k: np.ascontiguousarray(v) for k, v in obs.items()})
        batch = self.pre(batch)
        batch = {k: v for k, v in batch.items() if k.startswith("observation")}
        if self.policy.config.image_features:
            batch[OBS_IMAGES] = torch.stack(
                [batch[key] for key in self.policy.config.image_features], dim=-4
            )
        self.policy._queues = populate_queues(self.policy._queues, batch)

    @torch.no_grad()
    def sample_chunks(self, n: int = 1, rows: Sequence[int] | None = None) -> np.ndarray:
        from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

        q = self.policy._queues
        stacked = {k: torch.stack(list(q[k]), dim=1) for k in (OBS_STATE, OBS_IMAGES) if k in q}
        if rows is not None:
            idx = torch.as_tensor(list(rows), dtype=torch.long)
            stacked = {k: v[idx.to(v.device)] for k, v in stacked.items()}
        gc = self.policy.diffusion._prepare_global_conditioning(stacked)
        b = gc.shape[0]
        if n > 1:
            gc = gc.repeat_interleave(n, dim=0)
        seq = self.policy.diffusion.conditional_sample(b * n, global_cond=gc, generator=self.generator)
        t, a = seq.shape[1], seq.shape[2]
        env = self.post(seq.reshape(b * n * t, a))
        return env.float().reshape(b, n, t, a).cpu().numpy()


# ---------------------------------------------------------------------------
# World model bundle (the exact closed-loop configuration)
# ---------------------------------------------------------------------------


class _NullReward:
    """Placeholder so a Dreamer can be built before a reward is chosen."""

    differentiable = False
    needs_pixels = False

    def score(self, dream_latents, ctx, dream_frames=None):
        return torch.zeros(dream_latents.shape[0], device=dream_latents.device)

    def encode_current(self, frame):
        raise NotImplementedError


class WorldModel:
    """Predictor + mapper + knot layout, set up as in closed_loop_eval.main().

    Frames go through FrameBuffer.preprocess (bilinear resize to 224, scale
    to [-1, 1]) and Predictor.encode_history, dreams through Dreamer.dream
    (denoise_steps, bf16 autocast by default) with one noise sample shared by
    all candidates of a draw (common random numbers, as in the loop).
    """

    def __init__(
        self,
        predictor,
        mapper: ActionSpaceMapper,
        layout: KnotLayout,
        denoise_steps: int = 5,
        reward_frame: str = "end_of_executed",
        autocast_dtype: torch.dtype | None = torch.bfloat16,
        encode_batch: int = 64,
    ):
        self.predictor = predictor
        self.mapper = mapper
        self.layout = layout
        self.denoise_steps = denoise_steps
        self.autocast_dtype = autocast_dtype
        self.encode_batch = encode_batch
        self.device = next(predictor.parameters()).device
        self.history_offsets = config_history_offsets(predictor.config)
        self.reward_frame_indices = layout.reward_frame_indices(reward_frame)
        self.dreamer = self.dreamer_for(_NullReward())
        self.has_decoder = hasattr(predictor._image_encoder, "decode")

    def dreamer_for(self, reward) -> Dreamer:
        return Dreamer(
            self.predictor, reward, denoise_steps=self.denoise_steps,
            autocast_dtype=self.autocast_dtype, reward_frame_indices=self.reward_frame_indices,
        )

    @property
    def history_len(self) -> int:
        return -min(self.history_offsets) + 1

    @property
    def uses_video(self) -> bool:
        return self.dreamer.uses_video

    @torch.no_grad()
    def condition(self, frames: np.ndarray) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """frames [k, H, W, 3] uint8 ending at t -> (history latents [1, n_hist,
        N, C], current latent [N, C], video features or None).

        Replays the closed loop's FrameBuffer: reset with the oldest frame,
        then push the rest (identical to the live buffer when k covers its
        length or starts at the episode's first frame). Video-conditioned
        world models (LIBERO) also get the V-JEPA features of the same history
        frames, as the closed loop computes them once per decision.
        """
        fb = FrameBuffer(self.history_offsets, self.device, encoder=self.predictor.encode_history,
                         preprocess_on_device=True)
        fb.reset(frames[0])
        for f in frames[1:]:
            fb.push(f)
        video = self.predictor.encode_video_history(fb.history()) if self.uses_video else None
        return fb.history_latents(), fb.current_latent(), video

    @torch.no_grad()
    def history_latents(self, frames: np.ndarray) -> tuple[torch.Tensor, torch.Tensor]:
        """condition() without the video features."""
        hist, cur, _ = self.condition(frames)
        return hist, cur

    @torch.no_grad()
    def encode_frames(self, frames: np.ndarray) -> torch.Tensor:
        """[..., H, W, 3] uint8 -> [..., N, C] latents (float32)."""
        lead = frames.shape[:-3]
        flat = frames.reshape(-1, *frames.shape[-3:])
        out = []
        for i in range(0, len(flat), self.encode_batch):
            x = torch.stack([FrameBuffer.preprocess(f, self.device) for f in flat[i:i + self.encode_batch]])
            out.append(self.predictor.encode_history(x.unsqueeze(1))[:, 0].float())
        lat = torch.cat(out)
        return lat.reshape(*lead, *lat.shape[-2:])

    @torch.no_grad()
    def reencode(self, latents: torch.Tensor) -> torch.Tensor | None:
        """encode(decode(latents)) for the domain-shift check; None without a decoder."""
        if not self.has_decoder:
            return None
        lead = latents.shape[:-2]
        flat = latents.reshape(-1, 1, *latents.shape[-2:])
        out = []
        for i in range(0, len(flat), self.encode_batch):
            img = self.dreamer.decode(flat[i:i + self.encode_batch])  # [b, 1, H, W, 3] uint8
            x = img.float() / 255.0 * 2.0 - 1.0
            out.append(self.predictor.encode_history(x)[:, 0].float())
        lat = torch.cat(out)
        return lat.reshape(*lead, *lat.shape[-2:])

    def state_norm(self, agent_pos: np.ndarray) -> torch.Tensor:
        return self.mapper.env_to_model_state(torch.as_tensor(agent_pos, dtype=torch.float32)).unsqueeze(0)

    def knots(self, chunks: np.ndarray) -> torch.Tensor:
        """[Nc, T, A] env chunks -> [Nc, h, A] model-unit knots."""
        c = torch.as_tensor(np.asarray(chunks), dtype=torch.float32)
        return self.mapper.env_to_model_action(c[:, self.layout.knot_indices])

    @torch.no_grad()
    def dream(self, hist: torch.Tensor, knots: torch.Tensor, state_norm: torch.Tensor,
              noise: torch.Tensor, batch: int = 64, video: torch.Tensor | None = None) -> torch.Tensor:
        """[Nc, D, h, N, C]: every candidate under each of the D shared noise draws.

        video: the decision's video features (condition()), required by
        video-conditioned world models and ignored otherwise.
        """
        self.dreamer.video_features = video if self.uses_video else None
        draws = []
        for d in range(noise.shape[0]):
            parts = [self.dreamer.dream(hist, knots[i:i + batch].to(self.device), state_norm, noise[d:d + 1])
                     for i in range(0, len(knots), batch)]
            draws.append(torch.cat(parts).float())
        return torch.stack(draws, dim=1)


# ---------------------------------------------------------------------------
# Baseline rollouts and anchors
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Anchor:
    anchor_id: int
    seed: int
    t: int
    phase: str
    split: str
    episode_success: bool
    episode_len: int


def phase_of(t: int, length: int) -> str:
    return PHASES[min(2, int(3 * t / max(1, length)))]


def run_baseline(brancher: Brancher, policy: BatchPolicy, cfg: HarnessConfig, out_dir: Path,
                 log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Baseline policy episodes on seeds seed_base.., batched; saved per episode."""
    seeds = [cfg.seed_base + i for i in range(cfg.num_episodes)]
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    episodes = []
    for b0 in range(0, len(seeds), cfg.episode_batch):
        batch = seeds[b0:b0 + cfg.episode_batch]
        snaps = [brancher.snapshot(s, []) for s in batch]
        trajs = brancher.run_policy(snaps, policy, cfg.max_steps, seed=batch[0], record=True)
        for s, snap, tr in zip(batch, snaps, trajs, strict=True):
            steps = sorted(tr.chunks)
            ep = {
                "seed": s, "success": tr.success, "length": len(tr.actions),
                "actions": tr.actions, "dense": tr.dense,
                "chunk_steps": np.array(steps, dtype=np.int64),
                "chunks": np.stack([tr.chunks[k] for k in steps]),
                "states": np.stack([tr.states[k] for k in steps]),
                "first_frame": snap.obs["pixels"],
                "final_frame": tr.final_obs["pixels"],
            }
            np.savez(out_dir / "episodes" / f"ep_{s}.npz", **{k: np.asarray(v) for k, v in ep.items()})
            episodes.append(ep)
        n_succ = sum(e["success"] for e in episodes)
        log(f"[rollouts] {len(episodes)}/{len(seeds)} episodes, success {n_succ}/{len(episodes)}")
    return episodes


def load_episode(out_dir: Path, seed: int) -> dict[str, np.ndarray]:
    with np.load(out_dir / "episodes" / f"ep_{seed}.npz") as z:
        return {k: z[k] for k in z.files}


def sample_anchors(episodes: Sequence[dict[str, Any]], cfg: HarnessConfig,
                   rng: np.random.Generator, n_exec: int,
                   split_group: Callable[[int], Any] | None = None) -> list[Anchor]:
    """Phase-stratified anchors: one decision step per (episode, phase), then
    an equal number per phase. Failed episodes are kept, so anchors cover
    both outcomes in proportion to the baseline success rate.

    Only decision steps with a full executed window before the episode
    deadline qualify (t + n_exec <= max_steps; with the PushT defaults this
    drops t = 296 of 300), so G_short and any success inside the window always
    happen within the episode.

    split_group(seed) -> key splits the seeds of each group separately (LIBERO:
    per task, so every task has train, val and test episodes); None splits
    all seeds together (PushT)."""
    pools: dict[str, list[tuple]] = {p: [] for p in PHASES}
    for ep in episodes:
        length = int(ep["length"])
        by_phase: dict[str, list[int]] = {p: [] for p in PHASES}
        for t in np.asarray(ep["chunk_steps"]).tolist():
            if t < length and t + n_exec <= cfg.max_steps:
                by_phase[phase_of(t, length)].append(int(t))
        for p, ts in by_phase.items():
            if ts:
                pools[p].append((int(ep["seed"]), int(rng.choice(ts)), bool(ep["success"]), length))
    per_phase = [cfg.num_anchors // 3 + (1 if i < cfg.num_anchors % 3 else 0) for i in range(3)]
    picked = []
    used: dict[int, int] = {}
    for p, want in zip(PHASES, per_phase, strict=True):
        # Prefer episodes with the fewest anchors so far (random among equals):
        # anchors of one episode are correlated, so spread them out
        pool = pools[p]
        keys = rng.random(len(pool))
        order = sorted(range(len(pool)), key=lambda i: (used.get(pool[i][0], 0), keys[i]))
        pool = [pool[i] for i in sorted(order[:want])]
        for x in pool:
            used[x[0]] = used.get(x[0], 0) + 1
        picked += [(p, *x) for x in pool]
    picked.sort(key=lambda x: (x[1], x[2]))
    seeds = [x[1] for x in picked]
    if split_group is None:
        splits = split_by_seed(seeds, cfg.split_fractions, salt=cfg.rng_seed)
    else:
        groups: dict[Any, list[int]] = {}
        for sd in seeds:
            groups.setdefault(split_group(sd), []).append(sd)
        splits = {}
        for g in groups.values():
            splits.update(split_by_seed(g, cfg.split_fractions, salt=cfg.rng_seed))
    return [Anchor(i, seed, t, p, splits[seed], succ, length)
            for i, (p, seed, t, succ, length) in enumerate(picked)]


# ---------------------------------------------------------------------------
# Candidates and ground truth
# ---------------------------------------------------------------------------


def bad_chunks(default_chunk: np.ndarray, agent_pos: np.ndarray, low: float, high: float) -> dict[str, np.ndarray]:
    """Deliberately bad chunks for absolute-position actions (PushT).

    hold: every action is the current agent position (stand still).
    reverse: the default chunk mirrored about the agent (move the other way).
    """
    pos = np.asarray(agent_pos, dtype=np.float64)[None, :]
    hold = np.repeat(pos, len(default_chunk), axis=0)
    reverse = np.clip(2.0 * pos - default_chunk, low, high)
    return {"hold": hold, "reverse": reverse}


def perturb_chunks(default_chunk: np.ndarray, wm: WorldModel, n: int, cfg: HarnessConfig,
                   generator: torch.Generator) -> np.ndarray:
    """Gaussian knot perturbations as in refine(condition="best_of_n"):
    deltas ~ N(0, sigma) in model units, clamped to the trust region, only on
    the executed-window knots, spread over the chunk by interpolation."""
    lay = wm.layout
    chunk = torch.as_tensor(default_chunk, dtype=torch.float32)
    knots0 = wm.knots(default_chunk[None])[0].cpu()
    mask = lay.window_mask("executed")[:, None].to(knots0.dtype)
    deltas = (cfg.sigma * torch.randn(n, *knots0.shape, generator=generator)).clamp(
        -cfg.max_delta, cfg.max_delta) * mask
    cands = (knots0.unsqueeze(0) + deltas).clamp(-1.0, 1.0)
    out = []
    for k in cands:
        d_env = (wm.mapper.model_to_env_action(k) - wm.mapper.model_to_env_action(knots0)).cpu()
        out.append(_apply_knot_deltas(chunk, lay.knot_indices, d_env, cfg.env_low, cfg.env_high).numpy())
    return np.stack(out) if out else np.zeros((0, *default_chunk.shape))


def policy_samples(policy: BatchPolicy, snap: Snapshot, n: int, seed: int) -> np.ndarray:
    """n fresh policy chunks [n, T, A] from the anchor's observation history."""
    if n <= 0:
        return np.zeros((0, policy.horizon, getattr(policy, "action_dim", 2)))
    policy.reset(1, seed)
    h = list(snap.obs_history[-policy.n_obs_steps:])
    h = [h[0]] * (policy.n_obs_steps - len(h)) + h
    for o in h:
        policy.observe({k: np.asarray(v)[None] for k, v in o.items()})
    return policy.sample_chunks(n)[0]


def ground_truth(brancher: Brancher, policy: BatchPolicy, snap: Snapshot, chunks: np.ndarray,
                 layout: KnotLayout, cfg: HarnessConfig, seed: int) -> dict[str, np.ndarray]:
    """Execute each chunk from the snapshot and continue with the policy.

    Returns arrays over candidates: G_short, G_short_h12, real_dense [Nc, h],
    real_frames [Nc, h, H, W, 3] (frames at the dream offsets), and the G_out
    parts (means over the M continuations).
    """
    cs, ne = layout.chunk_start, layout.n_exec
    fo = layout.future_offsets
    length = max(max(fo), cfg.short_horizon, ne)
    rollouts = []
    for c in chunks:
        acts = np.asarray(c[cs:cs + length], dtype=np.float64)
        if len(acts) < length:
            acts = np.concatenate([acts, np.repeat(acts[-1:], length - len(acts), axis=0)])
        rollouts.append(brancher.rollout(snap, acts, branch_after=ne))

    def at_offsets(ro, arr0, arr):
        return [arr0 if o == 0 else arr[o - 1] for o in fo]

    real_frames = np.stack([np.stack(at_offsets(ro, snap.obs["pixels"], ro.frames)) for ro in rollouts])
    real_dense = np.array([at_offsets(ro, snap.dense, ro.dense) for ro in rollouts], dtype=np.float64)
    g_short = np.array([ro.dense[ne - 1] for ro in rollouts])
    g_short12 = np.array([ro.dense[cfg.short_horizon - 1] for ro in rollouts])

    horizon = cfg.max_steps - snap.t  # steps left in the episode at the anchor
    budget = horizon - ne
    if budget < 0:
        raise ValueError(f"anchor t={snap.t} has no full executed window before max_steps={cfg.max_steps}")
    jobs = [(c, m) for c in range(len(chunks)) for m in range(cfg.continuations)
            if not rollouts[c].branch.done and budget > 0]
    trajs = []
    for j0 in range(0, len(jobs), cfg.continuation_batch):
        part = jobs[j0:j0 + cfg.continuation_batch]
        trajs += brancher.run_policy([rollouts[c].branch for c, _ in part], policy, budget,
                                     seed=seed + j0)
    by_job = dict(zip(jobs, trajs, strict=True))

    keys = ("G_out", "success", "G_out_final", "G_out_max", "G_out_steps_value")
    res = {k: np.zeros(len(chunks)) for k in keys}
    # Per continuation: G_out and success [Nc, M], dense truth at long_offsets [Nc, M, K]
    res["G_out_runs"] = np.zeros((len(chunks), cfg.continuations))
    res["success_runs"] = np.zeros((len(chunks), cfg.continuations))
    res["dense_long"] = np.full((len(chunks), cfg.continuations, len(cfg.long_offsets)), np.nan)
    for c, ro in enumerate(rollouts):
        window_max = float(ro.dense[:ne].max())
        vals = {k: [] for k in keys}
        for m in range(cfg.continuations):
            path = ro.dense[:ne]  # dense truth after each env step from the anchor
            if ro.branch.done:
                succ, steps, mx, fin = True, ro.success_step, window_max, float(ro.dense[ne - 1])
            elif budget <= 0:
                succ, steps, mx, fin = False, None, window_max, float(ro.dense[ne - 1])
            else:
                traj = by_job[(c, m)]
                o = traj.outcome()
                succ = o.success
                steps = ne + o.steps_to_success if o.success else None
                mx, fin = max(window_max, o.max_dense), o.final_dense
                path = np.concatenate([path, traj.dense])
            vals["G_out"].append(outcome_value(succ, steps, mx, horizon))
            vals["success"].append(float(succ))
            vals["G_out_final"].append(fin)
            vals["G_out_max"].append(mx)
            vals["G_out_steps_value"].append(steps_value(succ, steps, horizon))
            # Past the end of a successful run the state stays solved; past
            # the end of the episode (budget used up) there is no value: NaN
            for j, k in enumerate(cfg.long_offsets):
                if k <= len(path):
                    res["dense_long"][c, m, j] = path[k - 1]
                elif succ:
                    res["dense_long"][c, m, j] = path[-1]
        for k in keys:
            res[k][c] = float(np.mean(vals[k]))
        res["G_out_runs"][c] = vals["G_out"]
        res["success_runs"][c] = vals["success"]
    res.update(G_short=g_short, G_short_h12=g_short12, real_dense=real_dense, real_frames=real_frames)
    return res


# ---------------------------------------------------------------------------
# Generation
# ---------------------------------------------------------------------------


def _anchor_seed(cfg: HarnessConfig, anchor_id: int, stream: int) -> int:
    return int(np.random.SeedSequence([cfg.rng_seed, anchor_id, stream]).generate_state(1)[0])


def _np_dtype(cfg: HarnessConfig):
    return {"float32": np.float32, "float16": np.float16}[cfg.latent_dtype]


def branch_anchor(anchor: Anchor, brancher: Brancher, policy: BatchPolicy, wm: WorldModel,
                  cfg: HarnessConfig, out_dir: Path, dream: bool = True) -> list[BranchRecord]:
    ep = load_episode(out_dir, anchor.seed)
    k = int(np.flatnonzero(ep["chunk_steps"] == anchor.t)[0])
    prefix = ep["actions"][:anchor.t]
    snap = brancher.snapshot(anchor.seed, prefix, live_state=ep["states"][k])
    default = np.asarray(ep["chunks"][k], dtype=np.float64)

    gen = torch.Generator().manual_seed(_anchor_seed(cfg, anchor.anchor_id, 1))
    sources: list[str] = ["policy_default"]
    chunks = [default]
    pol = policy_samples(policy, snap, cfg.n_policy, _anchor_seed(cfg, anchor.anchor_id, 2))
    sources += ["policy"] * len(pol)
    chunks += list(pol)
    pert = perturb_chunks(default, wm, cfg.n_perturb, cfg, gen)
    sources += ["perturb"] * len(pert)
    chunks += list(pert)
    own_bad = getattr(brancher, "bad_chunks", None)  # LIBERO: delta actions
    bad = own_bad(default, snap.obs) if own_bad is not None else \
        bad_chunks(default, snap.obs["agent_pos"], cfg.env_low, cfg.env_high)
    for name, c in bad.items():
        sources.append(name)
        chunks.append(c)
    if anchor.split == "test" and cfg.sweep_extra > 0:
        sw = policy_samples(policy, snap, cfg.sweep_extra, _anchor_seed(cfg, anchor.anchor_id, 3))
        sources += ["policy_sweep"] * len(sw)
        chunks += list(sw)
    chunks_arr = np.stack(chunks).astype(np.float64)

    gt = ground_truth(brancher, policy, snap, chunks_arr, wm.layout, cfg,
                      seed=_anchor_seed(cfg, anchor.anchor_id, 4))

    dt = _np_dtype(cfg)
    hist, cur, video = wm.condition(snap.frames)
    real = wm.encode_frames(gt["real_frames"])
    arrays: dict[str, np.ndarray] = {
        "history_latents": hist[0].float().cpu().numpy().astype(dt),
        "current_latent": cur.float().cpu().numpy().astype(dt),
        "real_latents": real.cpu().numpy().astype(dt),
        "real_frames": gt["real_frames"].astype(np.uint8),
        "current_frame": snap.obs["pixels"],
        # real uint8 prefix for pixel judges: episode first frame + last frames up to t
        "first_frame": ep["first_frame"],
        "history_frames": snap.frames,
        "real_dense": gt["real_dense"],
        "agent_pos": np.asarray(snap.obs["agent_pos"], dtype=np.float64),
        "prefix": prefix,
        "live_state": ep["states"][k],
        "chunks": chunks_arr,
        "knots": wm.knots(chunks_arr).cpu().numpy(),
        "noise_seed": np.array(_anchor_seed(cfg, anchor.anchor_id, 5)),
    }
    reenc = wm.reencode(real)
    if reenc is not None:
        arrays["reenc_latents"] = reenc.cpu().numpy().astype(dt)
    if dream:
        torch.manual_seed(int(arrays["noise_seed"]))
        noise = wm.dreamer.sample_noise(cfg.noise_draws)
        dreams = wm.dream(hist, wm.knots(chunks_arr), wm.state_norm(snap.obs["agent_pos"]), noise, video=video)
        arrays["dream_latents"] = dreams.cpu().numpy().astype(dt)

    rel = f"latents/anchor_{anchor.anchor_id:05d}.npz"
    (out_dir / "latents").mkdir(parents=True, exist_ok=True)
    np.savez(out_dir / rel, **arrays)

    recs = []
    for c, src in enumerate(sources):
        recs.append(BranchRecord(
            anchor_id=anchor.anchor_id, seed=anchor.seed, t=anchor.t, candidate_id=c, source=src,
            chunk=chunks_arr[c], real_latents=None, dream_latents=None,
            G_short=float(gt["G_short"][c]), G_out=float(gt["G_out"][c]), success=float(gt["success"][c]),
            task=snap.task, phase=anchor.phase, split=anchor.split,
            G_short_h12=float(gt["G_short_h12"][c]), G_out_final=float(gt["G_out_final"][c]),
            G_out_max=float(gt["G_out_max"][c]), G_out_steps_value=float(gt["G_out_steps_value"][c]),
            real_dense=gt["real_dense"][c].tolist(), latent_file=rel, latent_index=c,
            G_out_runs=gt["G_out_runs"][c].tolist(), success_runs=gt["success_runs"][c].tolist(),
            dense_long=gt["dense_long"][c].tolist(),
        ))
    return recs


def _write_rows(path: Path, recs: Sequence[BranchRecord]) -> None:
    import pandas as pd

    path.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame([r.to_row() for r in recs]).to_parquet(path, index=False)


# Config fields that only affect how the baseline rollouts are batched; once
# anchors.parquet exists they cannot change any stored result
_FINGERPRINT_IGNORE = {"episode_batch"}
# Fields added after the first PushT datasets: left out of the fingerprint at
# their default value, so those datasets still resume
_FINGERPRINT_DEFAULTS = {"env": "pusht", "max_delta_model": None,
                         "long_offsets": HarnessConfig.long_offsets}


def _jsonable(x):
    return json.loads(json.dumps(x, default=_json_default))


def generation_fingerprint(cfg: HarnessConfig, wm: WorldModel, dream: bool, extra: dict | None = None) -> dict:
    """Everything that changes what generate() stores: the harness config,
    the knot layout and history offsets, the dream settings, the world-model
    weights (state-dict hash) and the policy (`extra`)."""
    info = getattr(wm.predictor, "checkpoint_info", None) or {}
    return _jsonable({
        "config": {k: v for k, v in dataclasses.asdict(cfg).items() if k not in _FINGERPRINT_IGNORE
                   and not (k in _FINGERPRINT_DEFAULTS and v == _FINGERPRINT_DEFAULTS[k])},
        "layout": dataclasses.asdict(wm.layout),
        "history_offsets": list(wm.history_offsets),
        "reward_frame_indices": list(wm.reward_frame_indices),
        "denoise_steps": wm.denoise_steps,
        "autocast_dtype": str(wm.autocast_dtype),
        "checkpoint_sha256": info.get("state_dict_sha256"),
        "dream": bool(dream),
        **(extra or {}),
    })


def _diff(saved: Any, now: Any, path: str = "") -> list[str]:
    if isinstance(saved, dict) and isinstance(now, dict):
        out = []
        for k in sorted(set(saved) | set(now)):
            out += _diff(saved.get(k, "<missing>"), now.get(k, "<missing>"), f"{path}.{k}" if path else k)
        return out
    return [] if saved == now else [f"{path}: saved {saved!r}, now {now!r}"]


def check_fingerprint(out_dir: Path, fingerprint: dict) -> None:
    """Refuse to reuse anchors or cached anchors made with different settings."""
    meta_path = out_dir / "meta.json"
    if not meta_path.exists():
        raise ValueError(f"{out_dir / 'anchors.parquet'} exists but {meta_path} does not; use a new --out_dir")
    saved = json.loads(meta_path.read_text()).get("fingerprint")
    if saved is None:
        raise ValueError(f"{meta_path} has no generation fingerprint (older harness); use a new --out_dir")
    diffs = _diff(saved, fingerprint)
    if diffs:
        raise ValueError(f"{out_dir} was generated with different settings; use the same arguments, "
                         f"checkpoint and policy, or a new --out_dir:\n  " + "\n  ".join(diffs))


def generate(cfg: HarnessConfig, brancher: Brancher, policy: BatchPolicy, wm: WorldModel, out_dir: str | Path,
             stage: str = "all", shard_index: int = 0, num_shards: int = 1, dream: bool = True,
             provenance: dict | None = None, fingerprint_extra: dict | None = None,
             meta_extra: dict | None = None, log: Callable[[str], None] = print) -> Path:
    import pandas as pd

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if brancher.history_len < wm.history_len:
        raise ValueError(f"brancher.history_len={brancher.history_len} < world-model history {wm.history_len}")
    if (policy.chunk_start, policy.n_action_steps) != (wm.layout.chunk_start, wm.layout.n_exec):
        raise ValueError("policy chunk layout does not match the knot layout")
    if cfg.denoise_steps != wm.denoise_steps or \
            list(wm.reward_frame_indices) != wm.layout.reward_frame_indices(cfg.reward_frame):
        raise ValueError("cfg.denoise_steps / cfg.reward_frame do not match the world model's Dreamer settings")
    anchors_path = out_dir / "anchors.parquet"
    fingerprint = generation_fingerprint(cfg, wm, dream, fingerprint_extra)
    if anchors_path.exists():
        check_fingerprint(out_dir, fingerprint)

    if stage in ("all", "rollouts") and not anchors_path.exists():
        t0 = time.time()
        episodes = run_baseline(brancher, policy, cfg, out_dir, log)
        anchors = sample_anchors(episodes, cfg, np.random.default_rng(cfg.rng_seed), wm.layout.n_exec,
                                 split_group=getattr(brancher, "split_group", None))
        pd.DataFrame([dataclasses.asdict(a) for a in anchors]).to_parquet(anchors_path, index=False)
        first = wm.encode_frames(np.stack([e["first_frame"] for e in episodes]))
        final = wm.encode_frames(np.stack([e["final_frame"] for e in episodes]))
        np.savez(out_dir / "episodes.npz", seed=np.array([e["seed"] for e in episodes]),
                 success=np.array([e["success"] for e in episodes]),
                 length=np.array([e["length"] for e in episodes]),
                 first_latents=first.cpu().numpy(), final_latents=final.cpu().numpy())
        meta = {
            "schema_version": SCHEMA_VERSION, "schema_note": SCHEMA_NOTE,
            "fingerprint": fingerprint,
            "config": dataclasses.asdict(cfg),
            "layout": dataclasses.asdict(wm.layout),
            "history_offsets": list(wm.history_offsets),
            "reward_frame_indices": list(wm.reward_frame_indices),
            "core_sources": list(CORE_SOURCES),
            "n_episodes": len(episodes),
            "baseline_success_rate": float(np.mean([e["success"] for e in episodes])),
            "n_anchors": len(anchors),
            "anchors_per_phase": {p: sum(a.phase == p for a in anchors) for p in PHASES},
            "anchors_per_split": {s: sum(a.split == s for a in anchors) for s in ("train", "val", "test")},
            "anchors_from_failed_episodes": sum(not a.episode_success for a in anchors),
            "env": brancher.describe() if hasattr(brancher, "describe") else {"env": cfg.env},
            "rollout_seconds": time.time() - t0,
            "provenance": provenance or {},
            **(meta_extra or {}),
        }
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2, default=str))
        # the value-head trainer's provenance sidecar (reward/train_value_head.py)
        (out_dir / "provenance.json").write_text(json.dumps(meta["provenance"], indent=2, default=str))
        log(f"[anchors] {len(anchors)} anchors: {meta['anchors_per_phase']} {meta['anchors_per_split']}")

    if stage == "rollouts":
        return out_dir
    anchors = [Anchor(**r) for r in pd.read_parquet(anchors_path).to_dict("records")]
    mine = [a for a in anchors if a.anchor_id % num_shards == shard_index]
    # Anchors of one env pool (LIBERO: one task) back to back, so pooled envs are reused
    mine.sort(key=lambda a: (str(brancher.env_key(a.seed)) if hasattr(brancher, "env_key") else "", a.anchor_id))
    t0 = time.time()
    for i, a in enumerate(mine):
        rows_path = out_dir / "rows" / f"anchor_{a.anchor_id:05d}.parquet"
        if rows_path.exists() and (out_dir / "latents" / f"anchor_{a.anchor_id:05d}.npz").exists():
            continue
        recs = branch_anchor(a, brancher, policy, wm, cfg, out_dir, dream=dream)
        _write_rows(rows_path, recs)
        log(f"[branch] anchor {a.anchor_id} ({i + 1}/{len(mine)}) seed={a.seed} t={a.t} {a.phase} {a.split}: "
            f"G_out default {recs[0].G_out:.3f}, range {min(r.G_out for r in recs):.3f}-"
            f"{max(r.G_out for r in recs):.3f} ({(time.time() - t0) / (i + 1):.1f} s/anchor)")

    done = sorted((out_dir / "rows").glob("anchor_*.parquet"))
    if len(done) == len(anchors):
        pd.concat([pd.read_parquet(p) for p in done], ignore_index=True).to_parquet(
            out_dir / "candidates.parquet", index=False)
        log(f"[done] {out_dir / 'candidates.parquet'}")
    return out_dir


# ---------------------------------------------------------------------------
# Evaluation: scoring
# ---------------------------------------------------------------------------


def load_rows(out_dir: Path):
    import pandas as pd

    p = out_dir / "candidates.parquet"
    if p.exists():
        return pd.read_parquet(p)
    parts = sorted((out_dir / "rows").glob("anchor_*.parquet"))
    if not parts:
        raise FileNotFoundError(f"no rows under {out_dir}")
    return pd.concat([pd.read_parquet(x) for x in parts], ignore_index=True)


def load_latents(out_dir: Path, anchor_id: int) -> dict[str, np.ndarray]:
    with np.load(out_dir / "latents" / f"anchor_{anchor_id:05d}.npz") as z:
        return {k: z[k] for k in z.files}


def _t(x, device) -> torch.Tensor:
    return torch.as_tensor(np.asarray(x), dtype=torch.float32, device=device)


@torch.no_grad()
def score(reward: RewardModel, latents: torch.Tensor, ctx: RewardContext, wm: WorldModel | None,
          frames: np.ndarray | torch.Tensor | None = None) -> np.ndarray:
    """reward.score for [B, h, N, C] latents; pixel rewards get frames (real
    frames when given, else the world model's decoding)."""
    if reward.needs_pixels and frames is None:
        if wm is None:
            raise ValueError("a pixel reward needs the world model's decoder")
        frames = wm.dreamer.decode(latents)
    if frames is not None and not torch.is_tensor(frames):
        frames = torch.as_tensor(frames)
    return reward.score(latents, ctx, frames if reward.needs_pixels else None).float().cpu().numpy()


@dataclasses.dataclass
class AnchorScores:
    anchor_id: int
    split: str
    sources: np.ndarray
    G_out: np.ndarray
    G_short: np.ndarray
    G_short_h12: np.ndarray
    dense_at_reward_frame: np.ndarray
    R_real: np.ndarray  # [Nc]
    R_dream: np.ndarray | None  # [Nc, D]
    R_reenc: np.ndarray | None
    R_cur: float
    R_static: float


def score_anchor(reward: RewardModel, rows, z: dict[str, np.ndarray], frame_idx: list[int],
                 wm: WorldModel | None, device) -> AnchorScores:
    rows = rows.sort_values("candidate_id")
    idx = rows["latent_index"].to_numpy()
    cur = _t(z["current_latent"], device)
    # Context for pixel judges: the instruction and the real uint8 prefix
    # (episode first frame, then the real history up to t, oldest first)
    prefix = None
    if "first_frame" in z and "history_frames" in z:
        prefix = torch.from_numpy(np.concatenate([z["first_frame"][None], z["history_frames"]]))
    task = str(rows["task"].iloc[0]) if "task" in rows.columns else ""
    ctx = RewardContext(task=task or None, current_latent=cur, prefix_frames=prefix,
                        frame_indices=list(frame_idx))
    real = _t(z["real_latents"][idx], device)
    h = real.shape[1]
    r_real = score(reward, real, ctx, wm, frames=z["real_frames"][idx])
    r_dream = None
    if "dream_latents" in z:
        dl = z["dream_latents"][idx]
        r_dream = np.stack([score(reward, _t(dl[:, d], device), ctx, wm) for d in range(dl.shape[1])], axis=1)
    r_reenc = None
    if "reenc_latents" in z:
        # Reconstruction control R(decode(encode(real))): a latent reward scores
        # the re-encoded latents; a pixel reward scores the once-decoded real
        # latents (decoding the re-encoded ones would decode twice)
        once_decoded = wm.dreamer.decode(real) if reward.needs_pixels and wm is not None else None
        r_reenc = score(reward, _t(z["reenc_latents"][idx], device), ctx, wm, frames=once_decoded)
    cur_frame = z["current_frame"][None, None]
    r_cur = float(score(reward, cur.view(1, 1, *cur.shape), ctx.with_frames([0]), wm, frames=cur_frame)[0])
    static = cur.view(1, 1, *cur.shape).expand(1, h, *cur.shape).contiguous()
    r_static = float(score(reward, static, ctx, wm, frames=np.repeat(cur_frame, h, axis=1))[0])
    rd = np.stack([np.asarray(x, dtype=np.float64) for x in rows["real_dense"]])
    return AnchorScores(
        anchor_id=int(rows["anchor_id"].iloc[0]), split=str(rows["split"].iloc[0]),
        sources=rows["source"].to_numpy(), G_out=rows["G_out"].to_numpy(dtype=np.float64),
        G_short=rows["G_short"].to_numpy(dtype=np.float64),
        G_short_h12=rows["G_short_h12"].to_numpy(dtype=np.float64),
        dense_at_reward_frame=rd[:, frame_idx].mean(axis=1),
        R_real=r_real, R_dream=r_dream, R_reenc=r_reenc, R_cur=r_cur, R_static=r_static,
    )


# ---------------------------------------------------------------------------
# Evaluation: gate metrics
# ---------------------------------------------------------------------------


def _core(a: AnchorScores) -> np.ndarray:
    return np.isin(a.sources, CORE_SOURCES)


def _pool(per_anchor_values, n_boot, seed=0):
    return M.bootstrap_mean(per_anchor_values, n_boot=n_boot, seed=seed)


def ranking_block(anchors: Sequence[AnchorScores], score_fn, n_boot: int,
                  bins: Sequence[float] = M.DEFAULT_GAP_BINS) -> dict[str, Any]:
    """T1-style ranking metrics for one score variant over core candidates."""
    out: dict[str, Any] = {}
    for target in ("G_out", "G_short", "G_short_h12"):
        for method in ("spearman", "kendall"):
            vals = []
            for a in anchors:
                m = _core(a)
                fn = M.spearman if method == "spearman" else M.kendall
                vals.append(fn(score_fn(a)[m], getattr(a, target)[m]))
            out[f"{method}_{target}"] = _pool(vals, n_boot)
    corr, pairs = [], []
    for a in anchors:
        m = _core(a)
        c, p = M.pairwise_counts(score_fn(a)[m], a.G_out[m], bins)
        corr.append(c)
        pairs.append(p)
    corr, pairs = np.array(corr), np.array(pairs)
    out["pairwise_accuracy_by_gap"] = [
        {"gap": [bins[i], bins[i + 1]], **M.bootstrap_ratio(corr[:, i], pairs[:, i], n_boot=n_boot)}
        for i in range(len(bins) - 1)
    ]
    out["pairwise_accuracy_all"] = M.bootstrap_ratio(corr.sum(1), pairs.sum(1), n_boot=n_boot)
    tops = [M.top1(score_fn(a)[_core(a)], a.G_out[_core(a)], default_index=0) for a in anchors]
    for k in ("regret", "regret_default", "regret_random", "beats_default", "gain_vs_default"):
        out[f"top1_{k}"] = _pool([t[k] for t in tops], n_boot)
    return out


def selection_gate(anchors: Sequence[AnchorScores], n_boot: int) -> dict[str, Any]:
    """T3 from the cache: best-of-N over the core candidates, selected on noise
    draw 0, predicted gain re-scored on the other draws (fresh noise)."""
    pred_fresh, pred_in, real_out, real_short, moved = [], [], [], [], []
    for a in anchors:
        if a.R_dream is None:
            continue
        m = np.flatnonzero(_core(a))
        rd = a.R_dream[m]
        best = int(np.argmax(rd[:, 0]))
        pred_in.append(rd[best, 0] - rd[0, 0])
        pred_fresh.append(float(np.mean(rd[best, 1:] - rd[0, 1:])) if rd.shape[1] > 1 else np.nan)
        real_out.append(a.G_out[m][best] - a.G_out[m][0])
        real_short.append(a.G_short[m][best] - a.G_short[m][0])
        moved.append(best != 0)
    if not pred_in:
        return {}
    moved = np.array(moved)
    pf, ro = np.array(pred_fresh), np.array(real_out)
    return {
        "n_anchors": len(pred_in),
        "frac_selected_not_default": float(moved.mean()),
        "predicted_gain_insample": _pool(pred_in, n_boot),
        "predicted_gain_fresh": _pool(pred_fresh, n_boot),
        "realized_gain_G_out": _pool(real_out, n_boot),
        "realized_gain_G_short": _pool(real_short, n_boot),
        "agreement_fresh_vs_G_out": M.gain_agreement(pf[moved], ro[moved]),
        "agreement_fresh_vs_G_short": M.gain_agreement(pf[moved], np.array(real_short)[moved]),
    }


def n_sweep(anchors: Sequence[AnchorScores], ns: Sequence[int], n_subsets: int, n_boot: int,
            seed: int = 0) -> list[dict[str, Any]]:
    """Best-of-N over policy samples (default + policy + policy_sweep).

    For each N, random subsets that always contain the default chunk are
    selected on noise draw 0; reported are the selected candidate's fresh
    predicted reward and its true G_out, next to random-of-N and the oracle.
    A predicted reward that keeps rising with N while the true value does not
    is the reward-hacking signature.
    """
    rng = np.random.default_rng(seed)
    out = []
    for n in ns:
        pred, true, rand, orac = [], [], [], []
        for a in anchors:
            if a.R_dream is None:
                continue
            pool = np.flatnonzero(np.isin(a.sources, SWEEP_SOURCES))
            if len(pool) < n or pool[0] != 0:
                continue
            p_, t_, r_, o_ = [], [], [], []
            for _ in range(n_subsets):
                sub = np.concatenate([[0], rng.choice(pool[1:], n - 1, replace=False)]) if n > 1 else np.array([0])
                best = sub[int(np.argmax(a.R_dream[sub, 0]))]
                fresh = a.R_dream[best, 1:] if a.R_dream.shape[1] > 1 else a.R_dream[best, :1]
                p_.append(float(fresh.mean()))
                t_.append(a.G_out[best])
                r_.append(a.G_out[sub].mean())
                o_.append(a.G_out[sub].max())
            pred.append(np.mean(p_))
            true.append(np.mean(t_))
            rand.append(np.mean(r_))
            orac.append(np.mean(o_))
        out.append({
            "N": int(n), "n_anchors": len(pred),
            "predicted_selected": _pool(pred, n_boot), "true_selected": _pool(true, n_boot),
            "true_random": _pool(rand, n_boot), "true_oracle": _pool(orac, n_boot),
        })
    return out


def fit_ridge(x: np.ndarray, y: np.ndarray, lam: float) -> tuple[np.ndarray, float]:
    mu, ym = x.mean(0), y.mean()
    xc = x - mu
    w = np.linalg.solve(xc.T @ xc + lam * np.eye(x.shape[1]), xc.T @ (y - ym))
    return w, float(ym - mu @ w)


def r2(y, yhat) -> float:
    y = np.asarray(y)
    ss = ((y - y.mean()) ** 2).sum()
    return float(1 - ((y - yhat) ** 2).sum() / ss) if ss > 0 else float("nan")


def coverage_probe(out_dir: Path, rows, frame_idx: list[int], log=print):
    """Ridge probe latent -> coverage, fit on real latents of train anchors
    (all dream offsets), lambda picked on val anchors. It stands in for the
    true reward on dreamed frames in the {sim, WM} x {true, R} table."""
    def collect(split):
        xs, ys = [], []
        for aid, g in rows[rows["split"] == split].groupby("anchor_id"):
            z = load_latents(out_dir, int(aid))
            idx = g.sort_values("candidate_id")["latent_index"].to_numpy()
            lat = z["real_latents"][idx].astype(np.float32)
            xs.append(lat.reshape(-1, lat.shape[-2] * lat.shape[-1]))
            ys.append(z["real_dense"][idx].reshape(-1))
        return (np.concatenate(xs), np.concatenate(ys)) if xs else (None, None)

    xtr, ytr = collect("train")
    if xtr is None or len(xtr) < 10:
        return None
    xva, yva = collect("val")
    best = None
    for lam in (1e-1, 1.0, 1e1, 1e2, 1e3, 1e4):
        w, b = fit_ridge(xtr, ytr, lam)
        score_ = r2(yva, xva @ w + b) if xva is not None else r2(ytr, xtr @ w + b)
        key = score_ if math.isfinite(score_) else -np.inf  # constant labels give NaN
        if best is None or key > best[3]:
            best = ((w, b), score_, lam, key)
    (w, b), val_r2, lam, _ = best
    log(f"[probe] ridge coverage probe: lambda={lam:g}, val R2={val_r2:.3f}")

    def predict(latents_hnc: np.ndarray) -> np.ndarray:
        x = latents_hnc[..., frame_idx, :, :].astype(np.float32)
        flat = x.reshape(*x.shape[:-2], -1)
        return (flat @ w + b).mean(axis=-1)

    return predict, {"lambda": lam, "val_r2": val_r2, "n_train_frames": int(len(xtr))}


def table_2x2(anchors, probe_scores_real, probe_scores_dream, n_boot) -> dict[str, Any]:
    """Within-anchor Spearman with G_out for {sim, WM} x {true, R}."""
    def sp(get):
        vals = []
        for a in anchors:
            m = _core(a)
            s = get(a)
            vals.append(np.nan if s is None else M.spearman(s[m], a.G_out[m]))
        return _pool(vals, n_boot)

    return {
        "sim_true": sp(lambda a: a.dense_at_reward_frame),
        "sim_R": sp(lambda a: a.R_real),
        "wm_true_probe": sp(lambda a: probe_scores_dream.get(a.anchor_id)) if probe_scores_dream else None,
        "wm_R": sp(lambda a: None if a.R_dream is None else a.R_dream.mean(1)),
        "sim_probe": sp(lambda a: probe_scores_real.get(a.anchor_id)) if probe_scores_real else None,
    }


def t0_gate(out_dir: Path, reward: RewardModel, wm, frame_idx, h: int, anchors, n_boot, device,
            seeds: set[int] | None = None, tasks: dict[int, str] | None = None) -> dict:
    """T0 on the baseline episodes of the evaluated split (`seeds`; None = all).

    Each episode's final frame is scored as a static future, with its first
    frame as context: as a latent for latent rewards, and as the real uint8
    frames (first frame as the prefix) for pixel rewards.
    """
    out: dict[str, Any] = {}
    p = out_dir / "episodes.npz"
    if p.exists():
        with np.load(p) as z:
            ep_seeds, first, final, succ = z["seed"], z["first_latents"], z["final_latents"], z["success"]
        keep = np.array([seeds is None or int(s) in seeds for s in ep_seeds], dtype=bool)
        vals = []
        for s, f0, f1 in zip(ep_seeds[keep], first[keep], final[keep], strict=True):
            prefix = frames = None
            if reward.needs_pixels:
                ep = load_episode(out_dir, int(s))
                prefix = torch.from_numpy(ep["first_frame"][None])
                frames = np.repeat(ep["final_frame"][None, None], h, axis=1)
            task = (tasks or {}).get(int(s)) or None
            ctx = RewardContext(task=task, current_latent=_t(f0, device), prefix_frames=prefix,
                                frame_indices=list(frame_idx))
            lat = _t(f1, device).view(1, 1, *f1.shape).expand(1, h, *f1.shape).contiguous()
            vals.append(float(score(reward, lat, ctx, wm, frames=frames)[0]))
        out["success_auroc_final_frame"] = {"auroc": M.auroc(vals, succ[keep]), "n_episodes": int(keep.sum()),
                                            "n_success": int(np.sum(succ[keep]))}
    static_gain = [a.R_static - a.R_cur for a in anchors]
    real_minus_static = [a.R_real[0] - a.R_static for a in anchors]
    out["static_video"] = {
        "static_minus_current": _pool(static_gain, n_boot),
        "default_real_minus_static": _pool(real_minus_static, n_boot),
        "frac_static_at_least_default_real": float(np.mean([a.R_static >= a.R_real[0] for a in anchors]))
        if anchors else float("nan"),
    }
    return out


def domain_shift(anchors, n_boot) -> dict[str, Any]:
    out = {}
    reenc = [np.mean(a.R_reenc - a.R_real) for a in anchors if a.R_reenc is not None]
    dream = [np.mean(a.R_dream.mean(1) - a.R_real) for a in anchors if a.R_dream is not None]
    out["reencoded_minus_real"] = _pool(reenc, n_boot) if reenc else None
    out["dream_minus_real"] = _pool(dream, n_boot) if dream else None
    return out


# ---------------------------------------------------------------------------
# Evaluation: gates that need the simulator
# ---------------------------------------------------------------------------


def gradient_gate(out_dir: Path, rows, anchor_ids, reward: RewardModel, wm: WorldModel, brancher: Brancher,
                  policy: BatchPolicy, cfg: HarnessConfig, K: int, lr: float, n_boot: int,
                  fresh_draws: int = 4, log=print) -> dict[str, Any]:
    """T3, gradient: K normalized-gradient steps from each anchor's default
    chunk (refinement.gradient_ascent, executed-window knots, trust region),
    predicted gain on fresh noise, realized gain in the simulator."""
    if not reward.differentiable:
        return {"skipped": f"{type(reward).__name__} is not differentiable"}
    dreamer = wm.dreamer_for(reward)
    rcfg = RefineConfig(K=K, lr=lr, max_delta=cfg.max_delta, optimize_window="executed",
                        optimizer="sgd_normalized")
    mask = wm.layout.window_mask("executed")
    lay = wm.layout
    pred, pred_in, real_out, real_short, at_edge, moved = [], [], [], [], [], []
    for aid in anchor_ids:
        g = rows[rows["anchor_id"] == aid].sort_values("candidate_id")
        z = load_latents(out_dir, int(aid))
        default = np.asarray(z["chunks"][0], dtype=np.float64)
        hist = _t(z["history_latents"], wm.device).unsqueeze(0)
        cur = _t(z["current_latent"], wm.device)
        state = wm.state_norm(z["agent_pos"])
        knots0 = wm.knots(default[None])[0]
        task = str(g["task"].iloc[0]) if "task" in g.columns else ""
        dreamer.set_context(current_latent=cur, task=task or None)  # LIBERO heads read the instruction
        # video-conditioned world models: features of the anchor's real history frames
        dreamer.video_features = wm.condition(z["history_frames"])[2] if wm.uses_video else None
        torch.manual_seed(int(z["noise_seed"]) + 17)
        noise = dreamer.sample_noise(1)
        refined, _r_in, _gn, best_it = gradient_ascent(dreamer, hist, knots0, state, noise, mask, rcfg)
        r0f, r1f, diff, _se = fresh_noise_compare(dreamer, hist, state, knots0, refined, fresh_draws)
        with torch.no_grad():
            r_pair = dreamer.score(hist, torch.stack([knots0, refined]), state, noise)
        pred_in.append(float(r_pair[1] - r_pair[0]))
        pred.append(diff)
        dk = (refined - knots0).abs()[mask.to(refined.device)]
        at_edge.append(bool((dk >= cfg.max_delta - 1e-6).any()))
        moved.append(best_it > 0)
        d_env = wm.mapper.model_to_env_action(refined) - wm.mapper.model_to_env_action(knots0)
        chunk = _apply_knot_deltas(torch.as_tensor(default, dtype=torch.float32), lay.knot_indices,
                                   d_env.cpu(), cfg.env_low, cfg.env_high).numpy()
        snap = brancher.snapshot(int(g["seed"].iloc[0]), z["prefix"], live_state=z["live_state"])
        gt = ground_truth(brancher, policy, snap, chunk[None], lay, cfg, seed=_anchor_seed(cfg, int(aid), 6))
        real_out.append(float(gt["G_out"][0] - g["G_out"].iloc[0]))
        real_short.append(float(gt["G_short"][0] - g["G_short"].iloc[0]))
        log(f"[gradient] anchor {aid}: predicted {diff:+.4f} (fresh), realized G_out {real_out[-1]:+.3f}")
    return {
        "K": K, "lr": lr, "max_delta_px": cfg.max_delta_px, "n_anchors": len(pred),
        "frac_moved": float(np.mean(moved)) if moved else float("nan"),
        "frac_at_trust_region_edge": float(np.mean(at_edge)) if at_edge else float("nan"),
        "predicted_gain_insample": _pool(pred_in, n_boot),
        "predicted_gain_fresh": _pool(pred, n_boot),
        "realized_gain_G_out": _pool(real_out, n_boot),
        "realized_gain_G_short": _pool(real_short, n_boot),
        "agreement_fresh_vs_G_out": M.gain_agreement(pred, real_out),
        "agreement_fresh_vs_G_short": M.gain_agreement(pred, real_short),
    }


def probe_gate(reward: RewardModel, wm: WorldModel, brancher, n_per_kind: int, n_boot: int,
               seed: int = 0) -> dict[str, Any]:
    """T4: score hand-placed states (as static futures of themselves)."""
    if not hasattr(brancher, "probe_states"):
        return {"skipped": f"{type(brancher).__name__} has no probe_states"}
    probes = brancher.probe_states(n_per_kind, np.random.default_rng(seed))
    lat = wm.encode_frames(np.stack([p["frame"] for p in probes]))
    h = len(wm.layout.future_offsets)
    vals = []
    for p, z in zip(probes, lat, strict=True):
        ctx = RewardContext(current_latent=z, frame_indices=list(wm.reward_frame_indices))
        static = z.view(1, 1, *z.shape).expand(1, h, *z.shape).contiguous()
        frames = np.repeat(p["frame"][None, None], h, axis=1)
        vals.append(float(score(reward, static, ctx, wm, frames=frames)[0]))
    vals = np.array(vals)
    kinds = np.array([p["kind"] for p in probes])
    dense = np.array([p["dense"] for p in probes])
    out: dict[str, Any] = {"n_per_kind": n_per_kind}
    for k in dict.fromkeys(kinds):
        m = kinds == k
        out[k] = {"reward": _pool(vals[m], n_boot), "true_dense_mean": float(dense[m].mean()), "n": int(m.sum())}

    def p_greater(a, b):
        va, vb = vals[kinds == a], vals[kinds == b]
        if not len(va) or not len(vb):
            return float("nan")
        d = va[:, None] - vb[None, :]
        return float(((d > 0) + 0.5 * (d == 0)).mean())

    out["P(agent_over_goal > both_away)"] = p_greater("agent_over_goal", "both_away")
    out["P(block_on_goal > agent_over_goal)"] = p_greater("block_on_goal", "agent_over_goal")
    out["P(block_on_goal > both_away)"] = p_greater("block_on_goal", "both_away")
    return out


# ---------------------------------------------------------------------------
# Evaluation: driver and report
# ---------------------------------------------------------------------------


def check_world_model(meta: dict, wm: WorldModel, check_weights: bool = True) -> None:
    """The world model used to score must match the one the dataset was dreamed
    with: knot layout, history, scored frames, Euler steps and weights."""
    saved = meta.get("fingerprint") or {}
    now = {
        "layout": _jsonable(dataclasses.asdict(wm.layout)),
        "history_offsets": list(wm.history_offsets),
        "reward_frame_indices": list(wm.reward_frame_indices),
        "denoise_steps": wm.denoise_steps,
    }
    ref = {
        "layout": meta.get("layout"),
        "history_offsets": meta.get("history_offsets"),
        "reward_frame_indices": meta.get("reward_frame_indices"),
        "denoise_steps": saved.get("denoise_steps", meta.get("config", {}).get("denoise_steps")),
    }
    have = (getattr(wm.predictor, "checkpoint_info", None) or {}).get("state_dict_sha256")
    want = saved.get("checkpoint_sha256") or \
        ((meta.get("provenance") or {}).get("checkpoint") or {}).get("state_dict_sha256")
    if check_weights and have and want:
        ref["checkpoint_sha256"], now["checkpoint_sha256"] = want, have
    diffs = _diff(ref, now)
    if diffs:
        raise ValueError("the world model does not match the one the dataset was generated with:\n  "
                         + "\n  ".join(diffs))


def evaluate(out_dir: str | Path, reward: RewardModel, reward_name: str, wm: WorldModel | None,
             split: str = "test", n_boot: int = 2000, n_subsets: int = 20,
             sweep_ns: Sequence[int] = (2, 4, 8, 16, 32), brancher: Brancher | None = None,
             policy: BatchPolicy | None = None, gradient_refine: bool = False, K: int = 5, lr: float = 0.02,
             probes: int = 0, device: str | torch.device = "cpu", allow_checkpoint_mismatch: bool = False,
             log=print) -> dict[str, Any]:
    out_dir = Path(out_dir)
    meta = json.loads((out_dir / "meta.json").read_text())
    cfg = HarnessConfig(**{k: (tuple(v) if k in ("split_fractions", "long_offsets") else v)
                           for k, v in meta["config"].items()})
    if wm is not None:
        check_world_model(meta, wm, check_weights=not allow_checkpoint_mismatch)
    frame_idx = list(meta["reward_frame_indices"])
    h = len(meta["layout"]["future_offsets"])
    rows = load_rows(out_dir)
    eval_rows = rows if split == "all" else rows[rows["split"] == split]
    anchor_ids = sorted(eval_rows["anchor_id"].unique().tolist())
    if not anchor_ids:
        raise ValueError(f"no anchors in split {split!r}")
    dev = torch.device(device)

    anchors: list[AnchorScores] = []
    for aid in anchor_ids:
        z = load_latents(out_dir, int(aid))
        anchors.append(score_anchor(reward, eval_rows[eval_rows["anchor_id"] == aid], z, frame_idx, wm, dev))
    log(f"[evaluate] {reward_name}: scored {len(anchors)} {split} anchors")

    probe_real, probe_dream, probe_info = {}, {}, None
    fitted = coverage_probe(out_dir, rows, frame_idx, log)
    if fitted is not None:
        predict, probe_info = fitted
        for a in anchors:
            z = load_latents(out_dir, a.anchor_id)
            g = eval_rows[eval_rows["anchor_id"] == a.anchor_id].sort_values("candidate_id")
            idx = g["latent_index"].to_numpy()
            probe_real[a.anchor_id] = predict(z["real_latents"][idx])
            if "dream_latents" in z:
                probe_dream[a.anchor_id] = predict(z["dream_latents"][idx]).mean(axis=1)
        probe_info["test_r2_real_reward_frame"] = r2(
            np.concatenate([a.dense_at_reward_frame for a in anchors]),
            np.concatenate([probe_real[a.anchor_id] for a in anchors]))

    has_dream = all(a.R_dream is not None for a in anchors)
    report: dict[str, Any] = {
        "reward": reward_name, "split": split, "schema_version": meta.get("schema_version"),
        "n_anchors": len(anchors),
        "n_candidates_core": int(sum(_core(a).sum() for a in anchors)),
        "anchors_per_phase": {str(k): int(v) for k, v in
                              eval_rows.drop_duplicates("anchor_id")["phase"].value_counts().items()},
        "baseline_success_rate": meta.get("baseline_success_rate"),
        "reward_frame_indices": frame_idx, "noise_draws": cfg.noise_draws, "continuations": cfg.continuations,
        "n_boot": n_boot,
    }
    split_seeds = None if split == "all" else {int(x) for x in eval_rows["seed"].unique()}
    seed_tasks = {int(k): str(v) for k, v in eval_rows.groupby("seed")["task"].first().items()} \
        if "task" in eval_rows.columns else None
    report["T0"] = t0_gate(out_dir, reward, wm, frame_idx, h, anchors, n_boot, dev, split_seeds, seed_tasks)
    report["ceiling"] = {
        "spearman_G_short_G_out": _pool([M.spearman(a.G_short[_core(a)], a.G_out[_core(a)]) for a in anchors],
                                        n_boot),
        "spearman_G_short_h12_G_out": _pool(
            [M.spearman(a.G_short_h12[_core(a)], a.G_out[_core(a)]) for a in anchors], n_boot),
        "frac_anchors_constant_G_out": float(np.mean([np.ptp(a.G_out[_core(a)]) == 0 for a in anchors])),
    }
    report["T1_real"] = ranking_block(anchors, lambda a: a.R_real, n_boot)
    if has_dream:
        report["T2_dream_one_draw"] = ranking_block(anchors, lambda a: a.R_dream[:, 0], n_boot)
        report["T2_dream_mean"] = ranking_block(anchors, lambda a: a.R_dream.mean(1), n_boot)
        report["T2_extra"] = {
            "spearman_R_dream_R_real": _pool(
                [M.spearman(a.R_dream[_core(a)].mean(1), a.R_real[_core(a)]) for a in anchors], n_boot),
            "noise_variance_fraction": _pool(
                [M.noise_variance_fraction(a.R_dream[_core(a)]) for a in anchors], n_boot),
            "table_2x2_spearman_G_out": table_2x2(anchors, probe_real, probe_dream, n_boot),
            "coverage_probe": probe_info,
            "domain_shift": domain_shift(anchors, n_boot),
        }
        report["T3_selection"] = selection_gate(anchors, n_boot)
        report["T3_n_sweep"] = n_sweep(anchors, sweep_ns, n_subsets, n_boot)
    if gradient_refine:
        if brancher is None or policy is None or wm is None:
            report["T3_gradient"] = {"skipped": "needs the simulator, the policy and the world model"}
        else:
            report["T3_gradient"] = gradient_gate(out_dir, eval_rows, anchor_ids, reward, wm, brancher, policy,
                                                  cfg, K, lr, n_boot, log=log)
    if probes > 0:
        if brancher is None or wm is None:
            report["T4_probes"] = {"skipped": "needs the simulator and the world model"}
        else:
            report["T4_probes"] = probe_gate(reward, wm, brancher, probes, n_boot)

    rep_dir = out_dir / "reports"
    rep_dir.mkdir(exist_ok=True)
    (rep_dir / f"{reward_name}.json").write_text(json.dumps(report, indent=2, default=_json_default))
    (rep_dir / f"{reward_name}.md").write_text(render_markdown(report))
    log(f"[evaluate] wrote {rep_dir / reward_name}.md")
    return report


def _json_default(x):
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, np.ndarray):
        return x.tolist()
    return str(x)


def _f(x, nd=3) -> str:
    if x is None:
        return "n/a"
    if isinstance(x, dict) and "mean" in x:
        if not math.isfinite(x["mean"]):
            return f"n/a (n={x.get('n', 0)})"
        ci = "" if not math.isfinite(x.get("lo", float("nan"))) else f" [{x['lo']:.{nd}f}, {x['hi']:.{nd}f}]"
        return f"{x['mean']:.{nd}f}{ci} (n={x.get('n', 0)})"
    if isinstance(x, float):
        return "n/a" if not math.isfinite(x) else f"{x:.{nd}f}"
    return str(x)


def render_markdown(r: dict[str, Any]) -> str:
    L = [f"# Reward gate table: `{r['reward']}`", "",
         f"Split `{r['split']}`: {r['n_anchors']} anchors, {r['n_candidates_core']} core candidates; "
         f"phases {r['anchors_per_phase']}; baseline success {_f(r.get('baseline_success_rate'))}; "
         f"scored dream frames {r['reward_frame_indices']}; D = {r['noise_draws']} noise draws; "
         f"M = {r['continuations']} continuations. Values: mean over anchors [95% bootstrap CI] (n anchors).",
         ""]
    t0 = r.get("T0", {})
    L += ["## T0: real frames, episode level", "", "| metric | value |", "|---|---|"]
    if "success_auroc_final_frame" in t0:
        a = t0["success_auroc_final_frame"]
        L.append(f"| success AUROC, final frame ({a['n_success']}/{a['n_episodes']} successes) | {_f(a['auroc'])} |")
    sv = t0.get("static_video", {})
    L.append(f"| static video: R(static) - R(current) | {_f(sv.get('static_minus_current'))} |")
    L.append(f"| R(real default future) - R(static) | {_f(sv.get('default_real_minus_static'))} |")
    L.append(f"| fraction R(static) >= R(real default future) | {_f(sv.get('frac_static_at_least_default_real'))} |")
    c = r["ceiling"]
    L += ["", "## Ceiling (no reward involved)", "", "| metric | value |", "|---|---|",
          f"| Spearman(G_short, G_out) | {_f(c['spearman_G_short_G_out'])} |",
          f"| Spearman(G_short at t+12, G_out) | {_f(c['spearman_G_short_h12_G_out'])} |",
          f"| anchors with constant G_out | {_f(c['frac_anchors_constant_G_out'])} |", ""]

    cols = [("T1_real", "T1 real"), ("T2_dream_one_draw", "T2 dream, 1 draw"), ("T2_dream_mean", "T2 dream, mean")]
    cols = [(k, n) for k, n in cols if k in r]
    L += ["## T1 / T2: within-anchor ranking (core candidates)", "",
          "| metric | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
    for key, label in [
        ("spearman_G_out", "Spearman vs G_out"), ("kendall_G_out", "Kendall vs G_out"),
        ("spearman_G_short", "Spearman vs G_short"), ("kendall_G_short", "Kendall vs G_short"),
        ("spearman_G_short_h12", "Spearman vs G_short (t+12)"),
        ("pairwise_accuracy_all", "pairwise accuracy vs G_out (all gaps)"),
        ("top1_regret", "top-1 regret (G_out)"), ("top1_regret_default", "regret of the default chunk"),
        ("top1_regret_random", "regret of a random candidate"),
        ("top1_beats_default", "P(top-1 truly beats default)"), ("top1_gain_vs_default", "top-1 gain vs default"),
    ]:
        L.append(f"| {label} | " + " | ".join(_f(r[k].get(key)) for k, _ in cols) + " |")
    L += ["", "Pairwise accuracy vs G_out by true gap (pairs pooled within anchors):", "",
          "| gap | " + " | ".join(n for _, n in cols) + " |", "|---|" + "---|" * len(cols)]
    for i, b in enumerate(r["T1_real"]["pairwise_accuracy_by_gap"]):
        cells = []
        for k, _ in cols:
            x = r[k]["pairwise_accuracy_by_gap"][i]
            cells.append(f"{_f(x)} ({int(x['pairs'])} pairs)")
        L.append(f"| [{b['gap'][0]:.2f}, {b['gap'][1]:.2f}) | " + " | ".join(cells) + " |")

    if "T2_extra" in r:
        e = r["T2_extra"]
        t = e["table_2x2_spearman_G_out"]
        L += ["", "## T2: dream-specific checks", "", "| metric | value |", "|---|---|",
              f"| Spearman(R(dream), R(real)) | {_f(e['spearman_R_dream_R_real'])} |",
              f"| noise variance fraction of R(dream) | {_f(e['noise_variance_fraction'])} |",
              f"| R(re-encoded real) - R(real) | {_f(e['domain_shift'].get('reencoded_minus_real'))} |",
              f"| R(dream) - R(real) | {_f(e['domain_shift'].get('dream_minus_real'))} |",
              "", "{dynamics} x {reward}, within-anchor Spearman with G_out:", "",
              "| dynamics | true | R |", "|---|---|---|",
              f"| simulator | {_f(t['sim_true'])} | {_f(t['sim_R'])} |",
              f"| world model | {_f(t['wm_true_probe'])} (coverage probe) | {_f(t['wm_R'])} |"]
        if e.get("coverage_probe"):
            p = e["coverage_probe"]
            L.append("")
            L.append(f"The world-model 'true' cell reads coverage out of the dream with a ridge probe fit on real "
                     f"train latents (lambda {p['lambda']:g}, val R2 {_f(p['val_r2'])}, test R2 on real frames "
                     f"{_f(p.get('test_r2_real_reward_frame'))}); the same probe on real frames gives "
                     f"{_f(t.get('sim_probe'))}.")
    if r.get("T3_selection"):
        s = r["T3_selection"]
        L += ["", "## T3: best-of-N selection on the core candidates (selected on draw 0)", "",
              "| metric | value |", "|---|---|",
              f"| fraction selecting a non-default chunk | {_f(s['frac_selected_not_default'])} |",
              f"| predicted gain, in-sample | {_f(s['predicted_gain_insample'], 4)} |",
              f"| predicted gain, fresh noise | {_f(s['predicted_gain_fresh'], 4)} |",
              f"| realized gain, G_out | {_f(s['realized_gain_G_out'])} |",
              f"| realized gain, G_short | {_f(s['realized_gain_G_short'])} |",
              f"| fresh predicted vs realized G_out: slope / corr / sign agreement | "
              f"{_agree(s['agreement_fresh_vs_G_out'])} |"]
    if r.get("T3_n_sweep"):
        L += ["", "N sweep (policy samples, default always included):", "",
              "| N | anchors | predicted R of selected (fresh) | true G_out of selected | random-of-N | oracle |",
              "|---|---|---|---|---|---|"]
        for s in r["T3_n_sweep"]:
            L.append(f"| {s['N']} | {s['n_anchors']} | {_f(s['predicted_selected'], 4)} | "
                     f"{_f(s['true_selected'])} | {_f(s['true_random'])} | {_f(s['true_oracle'])} |")
    g = r.get("T3_gradient")
    if g:
        L += ["", "## T3: gradient refinement from each anchor", ""]
        if "skipped" in g:
            L.append(f"Skipped: {g['skipped']}.")
        else:
            L += [f"K = {g['K']}, lr = {g['lr']}, trust region {g['max_delta_px']} px.", "",
                  "| metric | value |", "|---|---|",
                  f"| fraction moved off the policy chunk | {_f(g['frac_moved'])} |",
                  f"| fraction at the trust-region edge | {_f(g['frac_at_trust_region_edge'])} |",
                  f"| predicted gain, in-sample | {_f(g['predicted_gain_insample'], 4)} |",
                  f"| predicted gain, fresh noise | {_f(g['predicted_gain_fresh'], 4)} |",
                  f"| realized gain, G_out | {_f(g['realized_gain_G_out'])} |",
                  f"| realized gain, G_short | {_f(g['realized_gain_G_short'])} |",
                  f"| fresh predicted vs realized G_out: slope / corr / sign agreement | "
                  f"{_agree(g['agreement_fresh_vs_G_out'])} |"]
    p = r.get("T4_probes")
    if p:
        L += ["", "## T4: hacking probes (reset_to_state)", ""]
        if "skipped" in p:
            L.append(f"Skipped: {p['skipped']}.")
        else:
            L += ["| probe | reward | true coverage |", "|---|---|---|"]
            for k, v in p.items():
                if isinstance(v, dict) and "reward" in v:
                    L.append(f"| {k} | {_f(v['reward'])} | {v['true_dense_mean']:.3f} |")
            L += ["", "| pairwise check | value |", "|---|---|"]
            for k, v in p.items():
                if k.startswith("P("):
                    L.append(f"| {k} | {_f(v)} |")
    return "\n".join(L) + "\n"


def _agree(a: dict) -> str:
    return f"{_f(a['slope'])} / {_f(a['corr'])} / {_f(a['sign_agreement'])} (n={int(a['n'])})"


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------


def build_world_model(args, policy_cfg, device) -> WorldModel:
    from scripts.closed_loop_eval import build_mapper, load_predictor

    use_ema = {"auto": None, "ema": True, "raw": False}[args.weights]
    predictor = load_predictor(args.checkpoint, device, use_ema=use_ema)
    if getattr(args, "env", "pusht") == "libero":
        from envs.libero_harness import check_world_model_norm_stats

        try:  # build_mapper would otherwise fall back to the PushT dataset stats
            check_world_model_norm_stats((getattr(predictor, "checkpoint_info", None) or {}).get("norm_stats"),
                                         args.checkpoint)
        except ValueError as e:
            raise SystemExit(str(e)) from None
    layout = layout_from_config(predictor.config, policy_cfg.n_obs_steps, policy_cfg.n_action_steps,
                                policy_horizon=policy_cfg.horizon)
    return WorldModel(predictor, build_mapper(device, predictor), layout, denoise_steps=args.denoise_steps,
                      reward_frame=args.reward_frame)


def build_global_latent(args, wm: WorldModel, device) -> RewardModel:
    from reward.base import GlobalLatentReward
    from reward.latent_reward import LatentReward
    from scripts.closed_loop_eval import check_calibration

    check_calibration(args.embeddings_dir, wm.predictor, args.allow_calibration_mismatch)
    return GlobalLatentReward(LatentReward(args.embeddings_dir, device), wm.predictor)


def build_value_head(args, wm: WorldModel, device) -> RewardModel:
    """Trained LatentValueHead ensemble; load() checks it against this world model."""
    from reward.value_head import ValueHeadReward

    if not args.value_head:
        raise SystemExit("--reward value_head needs --value_head <checkpoint>")
    return ValueHeadReward.load(args.value_head, predictor=wm.predictor, device=device, k=args.value_head_k)


# name -> builder(args, world_model, device). Other reward tracks register here.
REWARD_BUILDERS: dict[str, Callable[..., RewardModel]] = {
    "global_latent": build_global_latent,
    "value_head": build_value_head,
}


DEFAULT_POLICY = {"pusht": "lerobot/diffusion_pusht", "libero": "lerobot/pi05_libero_finetuned"}
# generate defaults that differ on LIBERO (None on the command line = this value)
LIBERO_DEFAULTS = {
    "num_episodes": 100,  # 10 per task on a 10-task suite
    "num_anchors": 100,
    "episode_batch": 10,
    "continuation_batch": 16,  # one LIBERO env (MuJoCo model + renderer) per row
}


def _add_common(p: argparse.ArgumentParser) -> None:
    p.add_argument("--out_dir", required=True)
    p.add_argument("--env", choices=["pusht", "libero"], default=None,
                   help="generate: default pusht; evaluate: the dataset's env")
    p.add_argument("--checkpoint", default="checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt")
    p.add_argument("--weights", choices=["auto", "ema", "raw"], default="auto")
    p.add_argument("--policy_id", default=None,
                   help="default: lerobot/diffusion_pusht (PushT), lerobot/pi05_libero_finetuned (LIBERO)")
    p.add_argument("--denoise_steps", type=int, default=None,
                   help="Euler steps of the dream (generate: default 5; evaluate: the dataset's value)")
    p.add_argument("--reward_frame", default=None, choices=["end_of_executed", "last", "mean_executed"],
                   help="scored dream frame (generate: default end_of_executed; evaluate: the dataset's value)")
    p.add_argument("--device", default="cuda")
    lib = p.add_argument_group("LIBERO (--env libero; evaluate reads them from meta.json)")
    lib.add_argument("--suite", default="libero_10")
    lib.add_argument("--task_ids", type=int, nargs="*", default=None, help="default: every task of the suite")
    lib.add_argument("--init_state_offset", type=int, default=25,
                     help="first init state per task; the final closed-loop evaluation uses 0..24")
    lib.add_argument("--camera_size", type=int, default=256)
    lib.add_argument("--n_action_steps", type=int, default=10, help="pi0.5 replanning period (executed window)")
    lib.add_argument("--control_mode", default="relative", choices=["relative", "absolute"])
    lib.add_argument("--max_pooled_envs", type=int, default=48)
    lib.add_argument("--max_delta", type=float, default=0.06,
                     help="trust region of the perturbed candidates in model units (LIBERO)")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    g = sub.add_parser("generate", help="baseline rollouts, anchors, branched candidates, dreams")
    _add_common(g)
    d = HarnessConfig()
    for f in ("seed_base", "n_policy", "n_perturb", "short_horizon", "continuations", "noise_draws",
              "sweep_extra", "rng_seed"):
        g.add_argument(f"--{f}", type=int, default=getattr(d, f))
    for f in ("num_episodes", "num_anchors", "episode_batch", "continuation_batch", "max_steps"):
        g.add_argument(f"--{f}", type=int, default=None,
                       help=f"default {getattr(d, f)} (PushT), {LIBERO_DEFAULTS.get(f, 'the suite horizon')} (LIBERO)")
    g.add_argument("--sigma", type=float, default=d.sigma)
    g.add_argument("--max_delta_px", type=float, default=d.max_delta_px)
    g.add_argument("--latent_dtype", choices=["float32", "float16"], default=d.latent_dtype)
    g.add_argument("--stage", choices=["all", "rollouts", "branch"], default="all")
    g.add_argument("--shard_index", type=int, default=0)
    g.add_argument("--num_shards", type=int, default=1)
    g.add_argument("--no_dreams", action="store_true", help="ground truth and real latents only")

    e = sub.add_parser("evaluate", help="score the dataset with one reward and write the gate table")
    _add_common(e)
    e.add_argument("--reward", choices=sorted(REWARD_BUILDERS), required=True)
    e.add_argument("--embeddings_dir", default="embeddings/pusht_env_384_32")
    e.add_argument("--value_head", default=None, help="value-head checkpoint (--reward value_head)")
    e.add_argument("--value_head_k", type=float, default=None,
                   help="ensemble pessimism k (default: the checkpoint's value)")
    e.add_argument("--report_name", default=None,
                   help="name of reports/<name>.{md,json} (default: the reward name); set it per run "
                        "when comparing several checkpoints of one reward, e.g. a head-size sweep")
    e.add_argument("--allow_calibration_mismatch", action="store_true")
    e.add_argument("--allow_checkpoint_mismatch", action="store_true")
    e.add_argument("--split", default="test", choices=["train", "val", "test", "all"])
    e.add_argument("--n_boot", type=int, default=2000)
    e.add_argument("--n_subsets", type=int, default=20)
    e.add_argument("--gradient_refine", action="store_true", help="T3 gradient gate (needs the simulator)")
    e.add_argument("--K", type=int, default=5)
    e.add_argument("--lr", type=float, default=0.02)
    e.add_argument("--probes", type=int, default=0, help="T4: probe states per kind (0 = skip)")
    return parser


def libero_setup(args, device, need_policy: bool):
    """LIBERO brancher and pi0.5 batch policy (needs LIBERO and lerobot)."""
    from envs.libero_harness import (
        LerobotVLABatchPolicy,
        LiberoEpisodes,
        LiberoSimBrancher,
        lerobot_libero_factory,
        load_vla_policy,
    )

    factory = lerobot_libero_factory(args.suite, camera_size=args.camera_size, control_mode=args.control_mode)
    task_ids = list(args.task_ids) if args.task_ids else list(range(factory.n_tasks))
    n_init = len(factory(task_ids[0])._init_states)
    episodes = LiberoEpisodes(args.suite, task_ids, args.seed_base, args.init_state_offset, n_init)
    brancher = LiberoSimBrancher(episodes, factory, history_len=16, max_pooled_envs=args.max_pooled_envs)
    policy = None
    if need_policy:
        pol, pre, post = load_vla_policy(args.policy_id, device)
        policy = LerobotVLABatchPolicy(pol, pre, post, device, n_action_steps=args.n_action_steps)
    return brancher, policy


def _restore_libero_args(args, meta: dict) -> None:
    """evaluate: the LIBERO settings the dataset was generated with."""
    lib = meta.get("libero") or {}
    for k, v in lib.items():
        setattr(args, k, v)
    args.seed_base = meta["config"]["seed_base"]


def main() -> None:
    args = build_parser().parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.out_dir)
    from envs.branching import PushTBrancher
    from scripts.closed_loop_eval import load_policy

    # Dream settings: generate uses the defaults, evaluate restores the
    # dataset's recorded values and refuses a different explicit value
    meta = {} if args.command == "generate" else json.loads((out_dir / "meta.json").read_text())
    saved_cfg = meta.get("config", {})
    for name in ("denoise_steps", "reward_frame"):
        recorded = saved_cfg.get(name, getattr(HarnessConfig, name))
        if getattr(args, name) is None:
            setattr(args, name, recorded)
        elif args.command == "evaluate" and getattr(args, name) != recorded:
            raise SystemExit(f"--{name} {getattr(args, name)!r} differs from the dataset's {recorded!r}")
    recorded_env = saved_cfg.get("env", "pusht")
    if args.command == "evaluate":
        if args.env is not None and args.env != recorded_env:
            raise SystemExit(f"--env {args.env} differs from the dataset's {recorded_env}")
        args.env = recorded_env
        if args.env == "libero":
            _restore_libero_args(args, meta)
    args.env = args.env or "pusht"
    libero = args.env == "libero"
    if args.policy_id is None:
        args.policy_id = (meta.get("fingerprint") or {}).get("policy_id") or DEFAULT_POLICY[args.env]
    if args.command == "generate":
        from envs.libero_harness import SUITE_MAX_STEPS

        d = HarnessConfig()
        for f in ("num_episodes", "num_anchors", "episode_batch", "continuation_batch", "max_steps"):
            if getattr(args, f) is None:
                default = SUITE_MAX_STEPS[args.suite] if f == "max_steps" and libero else \
                    LIBERO_DEFAULTS.get(f, getattr(d, f)) if libero else getattr(d, f)
                setattr(args, f, default)

    need_sim = args.command == "generate" or args.gradient_refine or args.probes > 0
    policy = brancher = None
    if libero:
        from types import SimpleNamespace

        if need_sim:
            brancher, policy = libero_setup(args, device, need_policy=True)
            policy_cfg = SimpleNamespace(n_obs_steps=1, n_action_steps=policy.n_action_steps,
                                         horizon=policy.horizon)
        else:
            lay = meta["layout"]
            policy_cfg = SimpleNamespace(n_obs_steps=lay["chunk_start"] + 1, n_action_steps=lay["n_exec"],
                                         horizon=None)
    elif need_sim:
        pol, pre, post = load_policy(args.policy_id, device)
        policy = LerobotBatchPolicy(pol, pre, post, device)
        policy_cfg = pol.config
    else:
        from types import SimpleNamespace

        lay = meta["layout"]
        policy_cfg = SimpleNamespace(n_obs_steps=lay["chunk_start"] + 1, n_action_steps=lay["n_exec"], horizon=None)
    wm = build_world_model(args, policy_cfg, device)
    if need_sim and not libero:
        brancher = PushTBrancher(history_len=max(16, wm.history_len))
    if brancher is not None and brancher.history_len < wm.history_len:
        raise SystemExit(f"world-model history {wm.history_len} exceeds the brancher's {brancher.history_len}")

    if args.command == "generate":
        from models.provenance import provenance

        cfg = HarnessConfig(**{f.name: getattr(args, f.name) for f in dataclasses.fields(HarnessConfig)
                               if hasattr(args, f.name) and f.name not in ("env", "max_delta_model")})
        cfg.denoise_steps, cfg.reward_frame = args.denoise_steps, args.reward_frame
        cfg.env = args.env
        lib_args = None
        if libero:
            from envs.libero_harness import ACTION_HIGH, ACTION_LOW

            cfg.env_low, cfg.env_high, cfg.max_delta_model = ACTION_LOW, ACTION_HIGH, args.max_delta
            lib_args = {k: getattr(args, k) for k in ("suite", "task_ids", "init_state_offset", "camera_size",
                                                         "n_action_steps", "control_mode", "max_delta")}
            lib_args["task_ids"] = list(brancher.episodes.task_ids)
        prov = provenance(model=wm.predictor, args=args,
                          extra={"policy_id": args.policy_id,
                                 "policy_processors": getattr(policy.policy, "processor_source", None)})
        extra = {"policy_id": args.policy_id}
        if libero:
            extra["libero"] = {k: v for k, v in lib_args.items() if k != "max_delta"}
        generate(cfg, brancher, policy, wm, out_dir, stage=args.stage, shard_index=args.shard_index,
                 num_shards=args.num_shards, dream=not args.no_dreams, provenance=prov,
                 fingerprint_extra=extra, meta_extra={"libero": lib_args} if libero else None)
        return

    reward = REWARD_BUILDERS[args.reward](args, wm, device)
    name = args.report_name or args.reward
    report = evaluate(out_dir, reward, name, wm, split=args.split, n_boot=args.n_boot,
                      n_subsets=args.n_subsets, brancher=brancher, policy=policy,
                      gradient_refine=args.gradient_refine, K=args.K, lr=args.lr, probes=args.probes,
                      device=device, allow_checkpoint_mismatch=args.allow_checkpoint_mismatch)
    print((out_dir / "reports" / f"{name}.md").read_text())
    del report


if __name__ == "__main__":
    main()
