"""
Single checkpoint loader for Predictor checkpoints written by scripts/train.py.

Every evaluation entry point (closed loop, gates, open-loop evals, inference)
goes through load_predictor() so that all of them:
- rebuild PredictorConfig from every saved field (missing keys fall back to the
  dataclass defaults, which reproduce the behaviour of older checkpoints);
- strip the torch.compile "_orig_mod." prefix;
- apply EMA weights by the same rule (default: EMA when the checkpoint has it);
- enforce one strict key policy: unexpected keys raise, and missing keys are
  only allowed for frozen pretrained submodules that train.py never saves.

The loaded model carries a `checkpoint_info` dict (path, step, which weights
were used, state-dict SHA-256, ...) for provenance records.
"""

from __future__ import annotations

import dataclasses
import hashlib
import logging
from pathlib import Path
from typing import Any

import torch

from models.config import PredictorConfig

logger = logging.getLogger(__name__)

_COMPILE_PREFIX = "_orig_mod."

# Frozen pretrained submodules whose weights are rebuilt from their pretrained
# sources at construction time and therefore never stored in checkpoints
# (see Trainer.save_checkpoint). Documented here for reference; the loader
# derives the allowed missing set from requires_grad, which covers all of them.
FROZEN_PREFIXES = (
    "_image_encoder.vae.",  # SD-VAE (encoder_type="vae")
    "_image_encoder.vision_model.",  # SmolVLA vision tower
    "_image_encoder.connector.",  # SmolVLA connector
    "_image_encoder._vlm.",  # XVLA Florence2
    "_image_encoder._vision_tower.",  # PI05 SigLIP
    "_image_encoder._multi_modal_projector.",  # PI05 projector
    "_video_encoder.",  # V-JEPA 2 / DINOv3
)

# Runtime-only fields that are not part of the architecture
_RUNTIME_FIELDS = {"device", "dtype"}


class CheckpointKeyError(RuntimeError):
    """Raised when a checkpoint's keys do not match the rebuilt architecture."""


def strip_compile_prefix(state_dict: dict[str, Any]) -> dict[str, Any]:
    return {
        (k[len(_COMPILE_PREFIX):] if k.startswith(_COMPILE_PREFIX) else k): v
        for k, v in state_dict.items()
    }


def config_from_dict(model_config: dict[str, Any]) -> PredictorConfig:
    """Rebuild PredictorConfig from a saved dict.

    Unknown (deprecated) keys are dropped with a warning; keys that the saved
    dict lacks keep the dataclass defaults, which are the legacy behaviour.
    """
    field_names = {f.name for f in dataclasses.fields(PredictorConfig)} - _RUNTIME_FIELDS
    unknown = sorted(set(model_config) - field_names - _RUNTIME_FIELDS)
    if unknown:
        logger.warning("Ignoring unknown model_config keys in checkpoint: %s", unknown)
    kwargs = {}
    for k, v in model_config.items():
        if k not in field_names:
            continue
        if isinstance(v, tuple):
            v = list(v)
        kwargs[k] = v
    return PredictorConfig(**kwargs)


def state_dict_sha256(state_dict: dict[str, torch.Tensor]) -> str:
    """SHA-256 over sorted keys and raw tensor bytes (dtype-agnostic)."""
    h = hashlib.sha256()
    for k in sorted(state_dict):
        v = state_dict[k]
        h.update(k.encode())
        if isinstance(v, torch.Tensor):
            t = v.detach().cpu().contiguous().reshape(-1)
            h.update(str(t.dtype).encode())
            h.update(t.view(torch.uint8).numpy().tobytes())
        else:
            h.update(repr(v).encode())
    return h.hexdigest()


def allowed_missing_keys(model: torch.nn.Module) -> set[str]:
    """Keys train.py never saves: frozen parameters and buffers of frozen roots.

    Mirrors Trainer.save_checkpoint, which stores trainable parameters plus the
    buffers of top-level modules that contain at least one trainable parameter.
    """
    def root(name: str) -> str:
        return name.split(".")[0]

    frozen_params = {n for n, p in model.named_parameters() if not p.requires_grad}
    trainable_roots = {root(n) for n, p in model.named_parameters() if p.requires_grad}
    frozen_buffers = {n for n, _ in model.named_buffers() if root(n) not in trainable_roots}
    return frozen_params | frozen_buffers


def _torch_load(path: str | Path, device: torch.device | str) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False, mmap=True)
    except RuntimeError:
        # Legacy (non-zip) serialization does not support mmap
        return torch.load(path, map_location=device, weights_only=False)


def load_state_dict_strict(model: torch.nn.Module, state_dict: dict[str, torch.Tensor]) -> list[str]:
    """Load with the strict key policy; returns the (allowed) missing keys."""
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise CheckpointKeyError(f"Unexpected keys in checkpoint ({len(unexpected)}): {unexpected[:20]}")
    allowed = allowed_missing_keys(model)
    bad = [k for k in missing if k not in allowed]
    if bad:
        raise CheckpointKeyError(
            f"Checkpoint is missing {len(bad)} keys of trainable modules (architecture mismatch?): "
            f"{bad[:20]}"
        )
    return list(missing)


def load_predictor(
    path: str | Path,
    device: torch.device | str = "cpu",
    use_ema: bool | None = None,
    fallback_config: PredictorConfig | None = None,
    freeze: bool = True,
):
    """Load a Predictor checkpoint with one shared policy.

    Args:
        path: checkpoint written by scripts/train.py
        device: target device
        use_ema: True = require and apply EMA weights; False = raw weights;
            None = EMA if the checkpoint has an `ema_shadow`, else raw
        fallback_config: config to use when the checkpoint has no saved
            model_config (very old checkpoints only)
        freeze: eval() and requires_grad_(False) on the returned model

    Returns:
        Predictor with a `checkpoint_info` dict attribute.
    """
    from models.predictor import Predictor

    device = torch.device(device)
    ckpt = _torch_load(path, device)

    saved_cfg = (ckpt.get("config") or {}).get("model_config")
    if saved_cfg is not None:
        config = config_from_dict(dict(saved_cfg))
    elif fallback_config is not None:
        logger.warning("Checkpoint %s has no saved model_config; using the fallback config", path)
        config = fallback_config
    else:
        raise CheckpointKeyError(f"Checkpoint {path} has no saved model_config and no fallback was given")

    model = Predictor(config)
    state_dict = strip_compile_prefix(ckpt["model_state_dict"])

    has_ema = "ema_shadow" in ckpt and ckpt["ema_shadow"]
    if use_ema is None:
        use_ema = bool(has_ema)
    if use_ema:
        if not has_ema:
            raise CheckpointKeyError(f"use_ema=True but checkpoint {path} has no ema_shadow")
        ema = strip_compile_prefix(ckpt["ema_shadow"])
        model_keys = set(model.state_dict())
        stray = sorted(set(ema) - model_keys)
        if stray:
            raise CheckpointKeyError(f"EMA shadow has keys absent from the model: {stray[:20]}")
        state_dict = {**state_dict, **ema}

    missing = load_state_dict_strict(model, state_dict)
    model.to(device)
    if freeze:
        model.eval()
        model.requires_grad_(False)

    model.checkpoint_info = {
        "path": str(Path(path).resolve()) if Path(path).exists() else str(path),
        "step": ckpt.get("step"),
        "weights": "ema" if use_ema else "raw",
        "has_ema": bool(has_ema),
        "n_missing_frozen": len(missing),
        "state_dict_sha256": state_dict_sha256(state_dict),
        "norm_stats": ckpt.get("norm_stats"),
        "data_split": ckpt.get("data_split"),
    }
    logger.info(
        "[predictor] %s step=%s weights=%s hidden=%d layers=%d frozen_missing=%d",
        path, ckpt.get("step"), model.checkpoint_info["weights"],
        config.hidden_size, config.num_layers, len(missing),
    )
    print(
        f"[predictor] step={ckpt.get('step')} weights={model.checkpoint_info['weights']} "
        f"hidden={config.hidden_size} layers={config.num_layers} frozen_missing={len(missing)}"
    )
    return model
