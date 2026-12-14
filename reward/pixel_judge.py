"""
Robometer-4B as a pixel-space best-of-N judge for decoded dreams (LIBERO).

Phase 4.2 of review/REWARD_IMPL_PLAN.md; background in
review/REWARD_MODEL_OPTIONS.md sections 3.3 and 7. API details, commands and
cost estimates are in review/ROBOMETER_JUDGE.md.

Robometer (Qwen3-VL-4B plus progress and success heads) reads a frame
sequence and a task string and predicts, for every input frame, task progress
in [0, 1] and a success probability. Its backbone is a causal decoder, so the
prediction at frame i only sees frames 0..i: the frames of the shared real
prefix get identical predictions for every candidate.

Input assembled per candidate (oldest first, at most `max_frames` = 8):

    [episode first frame, 2 subsampled real history frames]   ctx.prefix_frames
    [dream frame 0, ..., dream frame `last`]                  decoded dream

`last` is the largest index in ctx.frame_indices (all dream frames when it is
None). If the sequence is too long, the dream frames are subsampled first
(keeping dream frame 0 and `last`), then the prefix (keeping its first and
last frame). All frames are resized to one size (the dream's, unless
`frame_size` is set) and kept as uint8.

Score modes (higher is better):

    progress_delta  progress[last] - progress[current]  (default; `current`
                    is dream frame 0, or the last real prefix frame)
    progress_last   progress[last]
    success_prob    success probability at `last`

The judge is not differentiable (the lerobot processor converts frames to PIL
images), so the refinement loop restricts it to best-of-N selection: refine()
refuses the "refine" and "null_refine" conditions for it.

Orientation: `image_flip="180"` rotates every frame (prefix and dream) by 180
degrees before the model sees it. Which LIBERO orientation Robometer was
trained on is not verified; gate T0 in scripts/robometer_real_frame_gate.py
compares both on real frames. The prefix and the dream must already share one
orientation (the world model's training orientation): the judge cannot fix a
mismatch between them.

Checkpoints: the default is `lerobot/Robometer-4B` (the lerobot port of
robometer/Robometer-4B). The Hub also lists `aliangdw/Robometer-4B-LIBERO`,
`aliangdw/Robometer-4B-LIBERO-No-Fail` and `aliangdw/Robometer-4B-LIBERO-Prog-Only`
(they look like the paper's LIBERO ablations). Their contents and whether the
lerobot loader accepts them (a lerobot `config.json` with `"type": "robometer"`
and a single `model.safetensors`) are UNVERIFIED.

Requires lerobot >= 0.6.0 (`lerobot.rewards`) with the `robometer` extra;
v0.7.1 is the version the API was checked against. The import is lazy, so this
module (and its tests, which mock the model) work on older environments.
"""

from __future__ import annotations

import dataclasses
import importlib
import importlib.metadata
import math
from collections.abc import Callable, Sequence

import numpy as np
import torch
import torch.nn.functional as F

from reward.base import RewardContext

__all__ = [
    "DEFAULT_CHECKPOINT",
    "Agreement",
    "JudgeOutput",
    "LerobotRobometerBackend",
    "RobometerJudge",
    "agreement",
    "even_indices",
    "flip_frames",
    "plan_sequence",
    "require_lerobot_rewards",
    "resize_uint8",
]

DEFAULT_CHECKPOINT = "lerobot/Robometer-4B"
MIN_LEROBOT_VERSION = (0, 6, 0)
MODES = ("progress_delta", "progress_last", "success_prob")
FLIPS = ("none", "180")
CURRENTS = ("dream0", "prefix_last")

# (frames uint8 [B, T, H, W, 3], tasks [B]) -> (progress [B, T], success [B, T])
Backend = Callable[[torch.Tensor, list[str]], tuple[torch.Tensor, torch.Tensor]]


# ---------------------------------------------------------------------------
# lerobot import guard
# ---------------------------------------------------------------------------


def _parse_version(v: str) -> tuple[int, ...]:
    parts = []
    for p in v.split("+")[0].split("."):
        digits = "".join(ch for ch in p if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
        if len(parts) == 3:
            break
    return tuple(parts)


def require_lerobot_rewards() -> str:
    """Return the installed lerobot version, or raise a clear ImportError when
    it predates `lerobot.rewards` (0.6.0)."""
    need = ".".join(map(str, MIN_LEROBOT_VERSION))
    try:
        version = importlib.metadata.version("lerobot")
    except importlib.metadata.PackageNotFoundError as e:
        raise ImportError(
            f"RobometerJudge needs lerobot >= {need} with the robometer extra "
            "(lerobot.rewards); lerobot is not installed"
        ) from e
    if _parse_version(version) < MIN_LEROBOT_VERSION:
        raise ImportError(
            f"RobometerJudge needs lerobot >= {need} (lerobot.rewards, first in v0.6.0; "
            f"lerobot-score in v0.7.1), found {version}. Upgrade the environment "
            "(review/REWARD_IMPL_PLAN.md Phase 0.3) and install the robometer extra."
        )
    try:
        importlib.import_module("lerobot.rewards")
    except ImportError as e:
        raise ImportError(
            f"lerobot {version} is installed but lerobot.rewards failed to import: {e}. "
            "Install the robometer extra (transformers, qwen-vl-utils, peft)."
        ) from e
    return version


# ---------------------------------------------------------------------------
# Backend: the real lerobot model and processor
# ---------------------------------------------------------------------------


class LerobotRobometerBackend:
    """Runs `RobometerRewardModel.predict_progress` through its lerobot preprocessor.

    Loading mirrors `lerobot-score` (v0.7.1): `RewardModelConfig.from_pretrained`
    (which sets `pretrained_path` and `pretrained_revision`), `make_reward_model`
    (weights, device, eval mode), and the Robometer preprocessor built with
    `max_frames=None` as in `make_robometer_frame_scorer`, since the judge caps
    and subsamples the sequence itself (the lerobot step would otherwise keep
    only the LAST `max_frames` frames).

    The preprocessor reads `observation[image_key]` as (B, T, C, H, W) frames
    (uint8 is passed through unchanged) and the task under `task_key`, a
    string or a list of B strings. `predict_progress` returns a RobometerOutput
    with `progress` and `success_probability`, both (B, T) float in [0, 1].
    All B sequences must have the same number of frames (the model stacks
    per-sample outputs).

    `model` and `preprocessor` can be injected (tests do this with fakes).
    """

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        revision: str | None = None,
        device: str = "cuda",
        model=None,
        preprocessor=None,
    ):
        self.lerobot_version = None
        if model is None:
            self.lerobot_version = require_lerobot_rewards()
            from lerobot.configs import RewardModelConfig
            from lerobot.rewards import make_reward_model, make_reward_pre_post_processors

            cfg = RewardModelConfig.from_pretrained(checkpoint, revision=revision)
            if cfg.type != "robometer":
                raise ValueError(f"{checkpoint} is a {cfg.type!r} reward model, not robometer")
            cfg.device = device
            model = make_reward_model(cfg)
            preprocessor, _ = make_reward_pre_post_processors(dataclasses.replace(cfg, max_frames=None))
        if preprocessor is None:
            raise ValueError("an injected model needs an injected preprocessor")
        self.model = model
        self.preprocessor = preprocessor
        self.checkpoint = checkpoint
        self.revision = revision
        cfg = model.config
        self.image_key = getattr(cfg, "image_key", "observation.images.top")
        self.task_key = getattr(cfg, "task_key", "task")
        self.max_frames = getattr(cfg, "max_frames", 8)

    @property
    def provenance(self) -> dict:
        return {"checkpoint": self.checkpoint, "revision": self.revision,
                "lerobot_version": self.lerobot_version}

    def __call__(self, frames: torch.Tensor, tasks: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        if frames.dtype != torch.uint8 or frames.ndim != 5 or frames.shape[-1] != 3:
            raise ValueError(f"expected uint8 [B, T, H, W, 3], got {frames.dtype} {tuple(frames.shape)}")
        video = frames.permute(0, 1, 4, 2, 3).contiguous()  # (B, T, C, H, W)
        task: str | list[str] = tasks[0] if len(set(tasks)) == 1 else list(tasks)
        with torch.inference_mode():
            batch = self.preprocessor({self.image_key: video, self.task_key: task})
            out = self.model.predict_progress(batch)
        return out.progress.float().cpu(), out.success_probability.float().cpu()


# ---------------------------------------------------------------------------
# Sequence assembly
# ---------------------------------------------------------------------------


def even_indices(n: int, k: int) -> list[int]:
    """k evenly spaced indices into range(n), including 0 and n - 1 when k >= 2."""
    if n <= 0 or k <= 0:
        return []
    if k >= n:
        return list(range(n))
    if k == 1:
        return [n - 1]
    return [int(round(x)) for x in np.linspace(0, n - 1, k)]


def plan_sequence(
    n_prefix: int, n_dream: int, max_frames: int, keep_newest_prefix: bool = False
) -> tuple[list[int], list[int]]:
    """Which prefix and dream frames enter the judge's sequence.

    Dream frames have priority (they are what is judged); dream frame 0 and
    the last one are always kept, and the prefix keeps its first frame (the
    episode start) whenever it is non-empty. With keep_newest_prefix (used by
    current="prefix_last", whose delta is taken at the newest real frame) the
    prefix also keeps its last frame, at the cost of one dream slot.
    """
    if max_frames < 3:
        raise ValueError(f"max_frames must be >= 3, got {max_frames}")
    if n_dream < 1:
        raise ValueError("need at least one dream frame")
    reserved = min(n_prefix, 2 if keep_newest_prefix else 1)
    dream_slots = min(n_dream, max_frames - reserved)
    dream_idx = even_indices(n_dream, dream_slots)
    prefix_slots = min(n_prefix, max_frames - len(dream_idx))
    prefix_idx = [0] if prefix_slots == 1 else even_indices(n_prefix, prefix_slots)
    return prefix_idx, dream_idx


def resize_uint8(frames: torch.Tensor, size: tuple[int, int]) -> torch.Tensor:
    """[..., H, W, 3] uint8 -> [..., size[0], size[1], 3] uint8 (bilinear, antialiased)."""
    if tuple(frames.shape[-3:-1]) == tuple(size):
        return frames
    lead = frames.shape[:-3]
    x = frames.reshape(-1, *frames.shape[-3:]).permute(0, 3, 1, 2).float()
    x = F.interpolate(x, size=size, mode="bilinear", align_corners=False, antialias=True)
    x = x.round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1)
    return x.reshape(*lead, *size, 3)


def flip_frames(frames: torch.Tensor, image_flip: str) -> torch.Tensor:
    """Rotate [..., H, W, 3] frames by 180 degrees ("180") or not ("none")."""
    if image_flip == "none":
        return frames
    if image_flip == "180":
        return torch.flip(frames, dims=(-3, -2))
    raise ValueError(f"image_flip must be one of {FLIPS}, got {image_flip!r}")


@dataclasses.dataclass
class JudgeOutput:
    """What the last scoring call saw and predicted (for logging)."""

    progress: torch.Tensor  # [B, T]
    success: torch.Tensor  # [B, T]
    current_pos: int
    last_pos: int
    prefix_idx: list[int]
    dream_idx: list[int]
    scores: torch.Tensor  # [B]


# ---------------------------------------------------------------------------
# The judge
# ---------------------------------------------------------------------------


class RobometerJudge:
    """RewardModel that scores decoded dreams with Robometer (best-of-N only).

    Args:
        checkpoint: Hub id or local path of a lerobot Robometer checkpoint.
        revision: Hub revision (commit, branch or tag) of the checkpoint.
        device: device for the model.
        mode: one of MODES (see the module docstring).
        image_flip: "none" or "180", applied to every frame.
        max_frames: cap on the sequence length (Robometer was trained with 8).
        current: frame the delta is taken from: "dream0" (dream frame 0, the
            world model's rendering of the current state) or "prefix_last"
            (the newest real prefix frame, which then always keeps a slot
            in the sequence).
        frame_size: (H, W) all frames are resized to; default the dream's size.
        predictor: world model, for encode_current() (the Dreamer's r_now).
        backend: callable (frames uint8 [B, T, H, W, 3], tasks) ->
            (progress [B, T], success [B, T]); default loads the lerobot model
            lazily on first use.
        max_batch: split B candidates into forward passes of at most this
            many (None: all B in one pass).
    """

    differentiable = False
    needs_pixels = True

    def __init__(
        self,
        checkpoint: str = DEFAULT_CHECKPOINT,
        *,
        revision: str | None = None,
        device: str = "cuda",
        mode: str = "progress_delta",
        image_flip: str = "none",
        max_frames: int = 8,
        current: str = "dream0",
        frame_size: tuple[int, int] | None = None,
        predictor=None,
        backend: Backend | None = None,
        max_batch: int | None = None,
    ):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
        if image_flip not in FLIPS:
            raise ValueError(f"image_flip must be one of {FLIPS}, got {image_flip!r}")
        if current not in CURRENTS:
            raise ValueError(f"current must be one of {CURRENTS}, got {current!r}")
        if max_frames < 3:
            raise ValueError(f"max_frames must be >= 3, got {max_frames}")
        self.checkpoint = checkpoint
        self.revision = revision
        self.device = device
        self.mode = mode
        self.image_flip = image_flip
        self.max_frames = max_frames
        self.current = current
        self.frame_size = None if frame_size is None else tuple(frame_size)
        self.predictor = predictor
        self.max_batch = max_batch
        self._backend = backend
        self.last: JudgeOutput | None = None

    @property
    def backend(self) -> Backend:
        if self._backend is None:
            self._backend = LerobotRobometerBackend(self.checkpoint, self.revision, self.device)
        return self._backend

    # ------------------------------------------------------------ assembly

    def assemble(
        self,
        future_frames: torch.Tensor,
        prefix_frames: torch.Tensor | None,
        frame_indices: Sequence[int] | None = None,
    ) -> tuple[torch.Tensor, int, int, list[int], list[int]]:
        """Build the model input for B candidates.

        future_frames: [B, h, H, W, 3] uint8 (decoded dream, or real future
            frames in the gates); frame 0 is the current state.
        prefix_frames: [P, H', W', 3] uint8 real prefix shared by all candidates.
        Returns (frames [B, T, S, S', 3] uint8, current_pos, last_pos,
        prefix_idx, dream_idx); flip already applied.
        """
        if future_frames.dtype != torch.uint8:
            raise ValueError(f"dream frames must be uint8, got {future_frames.dtype}")
        if future_frames.ndim != 5 or future_frames.shape[-1] != 3:
            raise ValueError(f"expected [B, h, H, W, 3] frames, got {tuple(future_frames.shape)}")
        b, h = future_frames.shape[:2]
        last = h - 1 if not frame_indices else max(frame_indices)
        if not 0 <= last < h:
            raise ValueError(f"frame index {last} outside the dream (h={h})")
        n_prefix = 0 if prefix_frames is None else int(prefix_frames.shape[0])
        if self.current == "prefix_last" and n_prefix == 0:
            raise ValueError("current='prefix_last' needs ctx.prefix_frames")
        prefix_idx, dream_idx = plan_sequence(n_prefix, last + 1, self.max_frames,
                                              keep_newest_prefix=self.current == "prefix_last")

        size = self.frame_size or tuple(future_frames.shape[2:4])
        dream = resize_uint8(future_frames[:, dream_idx], size)
        parts = []
        if prefix_idx:
            if prefix_frames.dtype != torch.uint8:
                raise ValueError(f"prefix frames must be uint8, got {prefix_frames.dtype}")
            prefix = resize_uint8(prefix_frames[prefix_idx].to(dream.device), size)
            parts.append(prefix.unsqueeze(0).expand(b, -1, -1, -1, -1))
        parts.append(dream)
        frames = flip_frames(torch.cat(parts, dim=1), self.image_flip)
        current_pos = len(prefix_idx) if self.current == "dream0" else len(prefix_idx) - 1
        return frames, current_pos, frames.shape[1] - 1, prefix_idx, dream_idx

    # ------------------------------------------------------------ scoring

    def predict(self, frames: torch.Tensor, tasks: list[str]) -> tuple[torch.Tensor, torch.Tensor]:
        """Run the backend under no_grad, in chunks of max_batch."""
        step = self.max_batch or frames.shape[0]
        prog, succ = [], []
        with torch.no_grad():
            for i in range(0, frames.shape[0], step):
                p, s = self.backend(frames[i:i + step], tasks[i:i + step])
                prog.append(p)
                succ.append(s)
        return torch.cat(prog).float(), torch.cat(succ).float()

    def score_sequences(
        self,
        future_frames: torch.Tensor,
        task: str,
        prefix_frames: torch.Tensor | None = None,
        frame_indices: Sequence[int] | None = None,
    ) -> torch.Tensor:
        """Score B future frame sequences sharing one prefix and task: [B]."""
        if not task:
            raise ValueError("RobometerJudge needs a task instruction (ctx.task)")
        frames, cur, last, p_idx, d_idx = self.assemble(future_frames, prefix_frames, frame_indices)
        progress, success = self.predict(frames, [task] * frames.shape[0])
        if self.mode == "progress_delta":
            scores = progress[:, last] - progress[:, cur]
        elif self.mode == "progress_last":
            scores = progress[:, last]
        else:
            scores = success[:, last]
        self.last = JudgeOutput(progress, success, cur, last, p_idx, d_idx, scores)
        return scores

    def score(
        self,
        dream_latents: torch.Tensor,
        ctx: RewardContext,
        dream_frames: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """[B] judge scores of B decoded dreams (see the module docstring)."""
        if dream_frames is None:
            raise ValueError("RobometerJudge needs decoded dream frames (needs_pixels=True)")
        scores = self.score_sequences(dream_frames, ctx.task, ctx.prefix_frames, ctx.frame_indices)
        return scores.to(dream_latents.device)

    def score_trajectories(
        self, frames: torch.Tensor, tasks: list[str] | str
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Raw per-frame (progress, success) [B, T] for whole real trajectories
        [B, T, H, W, 3] uint8 (gate T0). Subsampled to max_frames evenly
        (first and last kept), resized to frame_size if set, flip applied."""
        if frames.dtype != torch.uint8:
            raise ValueError(f"frames must be uint8, got {frames.dtype}")
        idx = even_indices(frames.shape[1], self.max_frames)
        x = frames[:, idx]
        if self.frame_size is not None:
            x = resize_uint8(x, self.frame_size)
        x = flip_frames(x, self.image_flip)
        tasks = [tasks] * x.shape[0] if isinstance(tasks, str) else list(tasks)
        return self.predict(x, tasks)

    @torch.no_grad()
    def encode_current(self, frame: torch.Tensor) -> torch.Tensor:
        """Latent [N, C] of the current frame with the world model's encoder
        (the Dreamer decodes it again for the judge)."""
        if self.predictor is None:
            raise RuntimeError("RobometerJudge.encode_current needs the world model (predictor=...)")
        dev = next(self.predictor.parameters()).device
        return self.predictor.encode_history(frame.to(dev).view(1, 1, *frame.shape[-3:]))[0, 0]

    def __repr__(self) -> str:
        return (f"RobometerJudge({self.checkpoint!r}, mode={self.mode!r}, "
                f"image_flip={self.image_flip!r}, max_frames={self.max_frames})")




# ---------------------------------------------------------------------------
# Veto helper
# ---------------------------------------------------------------------------


@dataclasses.dataclass
class Agreement:
    """Judge-versus-head comparison for one decision.

    chosen: candidate the head picked (argmax of head_scores unless given)
    original: index of the unrefined candidate
    accept: the judge does not rank `chosen` below `original` (within margin)
    head_gain, judge_gain: score(chosen) - score(original) under each reward
    spearman: rank correlation of head and judge over the B candidates
        (NaN when B < 3 or either is constant)
    execute: index to execute after the veto (chosen if accept else original)
    """

    chosen: int
    original: int
    accept: bool
    head_gain: float
    judge_gain: float
    spearman: float

    @property
    def execute(self) -> int:
        return self.chosen if self.accept else self.original


def _ranks(x: torch.Tensor) -> torch.Tensor:
    """Average ranks (ties share the mean rank), 0-based."""
    x = x.double()
    order = torch.argsort(x)
    ranks = torch.empty_like(x)
    ranks[order] = torch.arange(len(x), dtype=torch.float64)
    for v in torch.unique(x):
        m = x == v
        if m.sum() > 1:
            ranks[m] = ranks[m].mean()
    return ranks


def _spearman(a: torch.Tensor, b: torch.Tensor) -> float:
    if len(a) < 3:
        return math.nan
    ra, rb = _ranks(a), _ranks(b)
    ra, rb = ra - ra.mean(), rb - rb.mean()
    den = (ra.norm() * rb.norm()).item()
    return math.nan if den == 0 else float((ra * rb).sum().item() / den)


def agreement(
    head_scores: torch.Tensor | Sequence[float],
    judge_scores: torch.Tensor | Sequence[float],
    original: int = 0,
    chosen: int | None = None,
    margin: float = 0.0,
) -> Agreement:
    """Veto check: accept the head's choice only if the judge does not rank
    it below the original.

    head_scores, judge_scores: [B] scores of the same B candidates (for a
        gradient refinement, B = 2: the original and the refined dream).
    original: index of the original (unrefined) candidate.
    chosen: index of the head's choice (default: argmax of head_scores).
    margin: tolerance; accept when judge[chosen] >= judge[original] - margin.
    """
    h = torch.as_tensor(head_scores, dtype=torch.float64).flatten().cpu()
    j = torch.as_tensor(judge_scores, dtype=torch.float64).flatten().cpu()
    if h.shape != j.shape:
        raise ValueError(f"head and judge scores differ in shape: {tuple(h.shape)} vs {tuple(j.shape)}")
    c = int(torch.argmax(h)) if chosen is None else int(chosen)
    judge_gain = float(j[c] - j[original])
    return Agreement(
        chosen=c,
        original=int(original),
        accept=bool(c == original or judge_gain >= -margin),
        head_gain=float(h[c] - h[original]),
        judge_gain=judge_gain,
        spearman=_spearman(h, j),
    )
