"""Reward interface v2 (reward/base.py): legacy equivalence of the wrapped
LatentReward, context plumbing, pixel decoding, and the gradient guard."""

import numpy as np
import pytest
import torch

from data.utils import NormStat
from reward.base import (
    GlobalLatentReward,
    RewardContext,
    RewardModel,
    as_reward_model,
    score_with_uncertainty,
    select_frames,
)
from scripts.refinement import (
    ActionSpaceMapper,
    Dreamer,
    FrameBuffer,
    KnotLayout,
    RefineConfig,
    refine,
)

LAYOUT = KnotLayout(chunk_start=1, action_offsets=[0, 3, 6, 9, 12],
                    future_offsets=[0, 3, 6, 9, 12], n_exec=8)


class _Calibrated:
    """LatentReward's `calibrated` API: [..., N, C] -> [...]."""

    def calibrated(self, latents):
        return latents.float().mean(dim=(-1, -2)) * 3.0 + latents.float()[..., 0, 0]


class _Recorder:
    """Records what the loop passes to the reward."""

    needs_pixels = False

    def __init__(self, differentiable=True, needs_pixels=False):
        self.differentiable = differentiable
        self.needs_pixels = needs_pixels
        self.calls = []

    def score(self, dream_latents, ctx, dream_frames=None):
        self.calls.append((dream_latents.shape, ctx, None if dream_frames is None else dream_frames))
        return dream_latents.float().mean(dim=(1, 2, 3))

    def encode_current(self, frame):
        return torch.zeros(4, 2)


def _mapper():
    s = NormStat(mean=np.array([256.0, 256.0]), std=np.array([100.0, 100.0]),
                 min=np.array([0.0, 0.0]), max=np.array([512.0, 512.0]))
    return ActionSpaceMapper(s, s, torch.device("cpu"))


def _chunk():
    torch.manual_seed(1)
    return 200.0 + 50.0 * torch.rand(16, 2)


def _hist(predictor):
    torch.manual_seed(2)
    return predictor.encode_history(torch.rand(1, 5, 224, 224, 3) * 2 - 1)


# ---------------------------------------------------------------- unit


def test_select_frames_suffix_is_a_slice_and_gather_otherwise():
    x = torch.arange(2 * 5 * 3 * 2, dtype=torch.float32).view(2, 5, 3, 2)
    assert torch.equal(select_frames(x, [3, 4]), x[:, -2:])
    assert torch.equal(select_frames(x, [1, 3]), x[:, [1, 3]])
    assert torch.equal(select_frames(x, None), x)


def test_global_latent_reward_matches_legacy_scoring():
    torch.manual_seed(0)
    dreamed = torch.randn(3, 5, 9, 4)
    inner = _Calibrated()
    r = GlobalLatentReward(inner, predictor=None)
    assert isinstance(r, RewardModel)
    # legacy Dreamer.score: calibrated(dreamed[:, -k:]).mean(-1)
    assert torch.equal(r.score(dreamed, RewardContext(frame_indices=[4])),
                       inner.calibrated(dreamed[:, -1:]).mean(dim=-1))
    assert torch.equal(r.score(dreamed, RewardContext(frame_indices=[1, 2])),
                       inner.calibrated(dreamed[:, [1, 2]]).mean(dim=-1))
    assert torch.equal(r.per_frame(dreamed[0]), inner.calibrated(dreamed[0]))


def test_as_reward_model_wraps_and_rejects():
    assert isinstance(as_reward_model(_Calibrated(), None), GlobalLatentReward)
    rec = _Recorder()
    assert as_reward_model(rec, None) is rec
    with pytest.raises(TypeError):
        as_reward_model(object(), None)


def test_score_with_uncertainty_fallback():
    rec = _Recorder()
    mean, std = score_with_uncertainty(rec, torch.ones(2, 5, 3, 2), RewardContext())
    assert std is None and mean.shape == (2,)


def test_context_with_frames_copies():
    ctx = RewardContext(task="push", frame_indices=[1])
    ctx2 = ctx.with_frames([3])
    assert ctx.frame_indices == [1] and ctx2.frame_indices == [3] and ctx2.task == "push"


def test_frame_buffer_prefix_frames():
    fb = FrameBuffer([-6, -3, 0], torch.device("cpu"), raw_history=7)
    frames = [np.full((8, 8, 3), i, dtype=np.uint8) for i in range(10)]
    fb.reset(frames[0])
    p = fb.prefix_frames(n_history=3, stride=3)
    # early in the episode: first frame + the frames that exist
    assert p.dtype == torch.uint8 and p[0, 0, 0, 0] == 0
    for f in frames[1:]:
        fb.push(f)
    p = fb.prefix_frames(n_history=3, stride=3)
    assert [int(x[0, 0, 0]) for x in p] == [0, 3, 6, 9]
    with pytest.raises(ValueError):
        fb.prefix_frames(n_history=4, stride=3)
    with pytest.raises(RuntimeError):
        FrameBuffer([-3, 0], torch.device("cpu")).prefix_frames(1)


# ---------------------------------------------------------------- tiny predictor


def test_current_reward_matches_legacy(tiny_predictor):
    inner = _Calibrated()
    dreamer = Dreamer(tiny_predictor, inner, denoise_steps=2, autocast_dtype=None)
    frame = torch.rand(224, 224, 3) * 2 - 1
    lat = tiny_predictor.encode_history(frame.view(1, 1, 224, 224, 3))[0, 0]
    assert dreamer.current_reward(frame) == inner.calibrated(lat).item()


def test_dreamer_passes_context_and_frame_indices(tiny_predictor):
    rec = _Recorder()
    dreamer = Dreamer(tiny_predictor, rec, denoise_steps=2, autocast_dtype=None,
                      reward_frame_indices=[2])
    dreamer.set_context(task="put the bowl on the plate")
    cur = torch.randn(196, 4)
    cfg = RefineConfig(trigger="absolute", theta=-1e9)  # never triggers
    refine("best_of_n", _chunk(), dreamer, _mapper(), _hist(tiny_predictor),
           torch.tensor([256.0, 256.0]), LAYOUT, cfg, current_latent=cur)
    shapes = {c[0] for c in rec.calls}
    assert all(len(s) == 4 and s[1] == 5 for s in shapes)  # whole dream [B, h, N, C]
    idx = [c[1].frame_indices for c in rec.calls]
    assert [2] in idx and [0] in idx  # scored frame and the dream-frame-0 r_now
    assert all(c[1].task == "put the bowl on the plate" for c in rec.calls)
    assert all(c[1].current_latent is cur for c in rec.calls)


def test_pixel_reward_gets_decoded_uint8_frames(tiny_predictor):
    rec = _Recorder(needs_pixels=True)
    dreamer = Dreamer(tiny_predictor, rec, denoise_steps=2, autocast_dtype=None)
    knots = torch.zeros(3, 5, 2)
    noise = dreamer.sample_noise()
    dreamer.score(_hist(tiny_predictor), knots, torch.zeros(1, 2), noise)
    frames = rec.calls[-1][2]
    assert frames is not None and frames.dtype == torch.uint8
    assert frames.shape[:2] == (3, 5) and frames.shape[-1] == 3


def test_gradient_refinement_refuses_non_differentiable_reward(tiny_predictor):
    dreamer = Dreamer(tiny_predictor, _Recorder(differentiable=False), denoise_steps=2,
                      autocast_dtype=None)
    cfg = RefineConfig(trigger="absolute", theta=1e9, K=1)
    args = (_chunk(), dreamer, _mapper(), _hist(tiny_predictor), torch.tensor([256.0, 256.0]),
            LAYOUT, cfg)
    with pytest.raises(ValueError, match="not differentiable"):
        refine("refine", *args)
    with pytest.raises(ValueError, match="not differentiable"):
        refine("null_refine", *args)
    refined, stats = refine("best_of_n", *args)  # selection is allowed
    assert stats.triggered
