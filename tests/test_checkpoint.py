"""Shared checkpoint loader: old-format checkpoints load, bad keys raise, EMA rule."""

import dataclasses

import pytest
import torch

from models.checkpoint import (
    CheckpointKeyError,
    allowed_missing_keys,
    load_predictor,
)
from models.predictor import Predictor
from tests.conftest import randomize, tiny_config


def _save(tmp_path, model, *, drop_new_keys=False, compile_prefix=False, ema=None, extra_keys=None,
          drop_keys=()):
    """Write a checkpoint in scripts/train.py's format."""
    mc = dataclasses.asdict(model.config)
    if drop_new_keys:
        for k in ("dim_aware_tokens", "causal_action_conditioning", "history_offsets",
                  "future_offsets", "action_offsets", "cnn_stats_mode"):
            mc.pop(k)
        mc["use_scalar_tokenizer"] = True  # a deprecated key some old checkpoints carry
    sd = {k: v for k, v in model.state_dict().items() if k not in drop_keys}
    if compile_prefix:
        sd = {f"_orig_mod.{k}": v for k, v in sd.items()}
    if extra_keys:
        sd.update(extra_keys)
    ckpt = {"step": 123, "model_state_dict": sd, "config": {"model_config": mc}}
    if ema is not None:
        ckpt["ema_shadow"] = ema
    path = tmp_path / "ckpt.pt"
    torch.save(ckpt, path)
    return path


@pytest.fixture
def model():
    torch.manual_seed(0)
    return randomize(Predictor(tiny_config()))


def test_old_format_checkpoint_loads_identically(tmp_path, model):
    path = _save(tmp_path, model, drop_new_keys=True, compile_prefix=True)
    loaded = load_predictor(path, "cpu")
    assert loaded.config.dim_aware_tokens is False
    assert loaded.config.history_offsets is None
    for (k, v), (k2, v2) in zip(model.state_dict().items(), loaded.state_dict().items(), strict=True):
        assert k == k2 and torch.equal(v, v2)
    assert loaded.checkpoint_info["weights"] == "raw"
    assert loaded.checkpoint_info["step"] == 123


def test_unexpected_key_raises(tmp_path, model):
    path = _save(tmp_path, model, extra_keys={"bogus.weight": torch.zeros(1)})
    with pytest.raises(CheckpointKeyError):
        load_predictor(path, "cpu")


def test_missing_trainable_key_raises(tmp_path, model):
    key = "_diffusion_transformer.final_linear.weight"
    path = _save(tmp_path, model, drop_keys=(key,))
    with pytest.raises(CheckpointKeyError):
        load_predictor(path, "cpu")


def test_missing_cnn_buffer_raises(tmp_path, model):
    # CNN encoder buffers belong to a trainable root and are always saved
    path = _save(tmp_path, model, drop_keys=("_image_encoder.latent_mean",))
    with pytest.raises(CheckpointKeyError):
        load_predictor(path, "cpu")


def test_allowed_missing_covers_frozen_modules():
    m = torch.nn.Module()
    m.frozen = torch.nn.Linear(2, 2)
    m.frozen.register_buffer("stat", torch.zeros(1))
    m.frozen.requires_grad_(False)
    m.train_me = torch.nn.Linear(2, 2)
    assert allowed_missing_keys(m) == {"frozen.weight", "frozen.bias", "frozen.stat"}


def test_ema_rule(tmp_path, model):
    name = "_diffusion_transformer.final_linear.bias"
    ema = {name: torch.full_like(model.state_dict()[name], 7.0)}
    path = _save(tmp_path, model, ema=ema)

    auto = load_predictor(path, "cpu")
    assert auto.checkpoint_info["weights"] == "ema"
    assert torch.all(auto.state_dict()[name] == 7.0)

    raw = load_predictor(path, "cpu", use_ema=False)
    assert raw.checkpoint_info["weights"] == "raw"
    assert torch.equal(raw.state_dict()[name], model.state_dict()[name])
    assert raw.checkpoint_info["state_dict_sha256"] != auto.checkpoint_info["state_dict_sha256"]


def test_use_ema_without_shadow_raises(tmp_path, model):
    path = _save(tmp_path, model)
    with pytest.raises(CheckpointKeyError):
        load_predictor(path, "cpu", use_ema=True)
