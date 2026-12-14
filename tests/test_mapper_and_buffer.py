"""ActionSpaceMapper round trip and FrameBuffer offsets versus the loader."""

import numpy as np
import pytest
import torch

from data.loader import frame_offsets
from data.utils import NormStat, Observation
from models.config import action_offsets, future_offsets, history_offsets
from scripts.refinement import ActionSpaceMapper, FrameBuffer
from tests.conftest import tiny_config


def _stat(lo, hi, mean, std):
    return NormStat(mean=np.array(mean, float), std=np.array(std, float),
                    min=np.array(lo, float), max=np.array(hi, float))


@pytest.fixture
def mapper():
    a = _stat([12.0, 25.0], [511.0, 511.0], [220.0, 300.0], [100.0, 90.0])
    s = _stat([0.0, 0.0], [512.0, 512.0], [256.0, 256.0], [120.0, 120.0])
    return ActionSpaceMapper(a, s, torch.device("cpu")), a


def test_mapper_round_trip(mapper):
    m, _ = mapper
    x = torch.rand(100, 2) * 470 + 30  # inside [min, max] (values outside are clamped)
    rt = m.model_to_env_action(m.env_to_model_action(x))
    assert (rt - x).abs().max() < 1e-3


def test_mapper_matches_training_normalizer(mapper):
    m, stat = mapper
    x = torch.rand(100, 2) * 512
    ref = Observation._normalize(x, stat)
    assert (ref - m.env_to_model_action(x)).abs().max() < 1e-5


@pytest.mark.parametrize("cfg_kw", [
    {},
    {"history_offsets": [-12, -9, -6, -3, 0], "future_offsets": [3, 6, 9, 12, 15],
     "action_offsets": [0, 3, 6, 9, 12]},
])
def test_offsets_match_loader(cfg_kw):
    cfg = tiny_config(**cfg_kw)
    loader = frame_offsets(cfg.horizon, cfg.horizon_skip, {
        "history": cfg.history_offsets, "future": cfg.future_offsets, "action": cfg.action_offsets})
    assert loader["history"] == history_offsets(cfg)
    assert loader["future"] == future_offsets(cfg)
    assert loader["action"] == action_offsets(cfg)
    fb = FrameBuffer(history_offsets(cfg), torch.device("cpu"))
    assert fb.offsets == loader["history"]


def test_legacy_offsets_reproduce_old_delta_timestamps():
    cfg = tiny_config()
    assert history_offsets(cfg) + future_offsets(cfg) == list(range(-15, 15, 3))
    assert action_offsets(cfg) == list(range(0, 15, 3))


def test_framebuffer_history_selects_offsets():
    fb = FrameBuffer([-12, -9, -6, -3, 0], torch.device("cpu"))
    frames = [np.full((96, 96, 3), i, dtype=np.uint8) for i in range(30)]
    fb.reset(frames[0])
    for f in frames[1:21]:
        fb.push(f)
    # newest frame index 20 -> history at 8, 11, 14, 17, 20
    vals = ((fb.history()[0, :, 0, 0, 0] + 1) / 2 * 255).round().tolist()
    assert vals == [8.0, 11.0, 14.0, 17.0, 20.0]


def test_framebuffer_latent_cache_matches_encoding(tiny_predictor):
    fb_plain = FrameBuffer([-15, -12, -9, -6, -3], torch.device("cpu"))
    fb_cache = FrameBuffer([-15, -12, -9, -6, -3], torch.device("cpu"),
                           encoder=tiny_predictor.encode_history)
    rng = np.random.default_rng(0)
    frames = [rng.integers(0, 255, (96, 96, 3), dtype=np.uint8) for _ in range(20)]
    for fb in (fb_plain, fb_cache):
        fb.reset(frames[0])
        for f in frames[1:]:
            fb.push(f)
    ref = tiny_predictor.encode_history(fb_plain.history())
    assert torch.allclose(fb_cache.history_latents(), ref, atol=1e-5)


def test_framebuffer_rejects_future_offsets():
    with pytest.raises(ValueError):
        FrameBuffer([-3, 3], torch.device("cpu"))
