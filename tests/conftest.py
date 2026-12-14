"""Shared fixtures: tiny CPU-only Predictor configurations (no downloads)."""

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from models.config import PredictorConfig  # noqa: E402


def tiny_config(**overrides) -> PredictorConfig:
    """CNN encoder (trainable, no pretrained weights) and a 2-layer DiT."""
    kw = {
        "image_channels": 4,
        "hidden_size": 32,
        "num_heads": 2,
        "num_layers": 2,
        "num_denoise_steps": 3,
        "encoder_type": "cnn",
        "cnn_base_channels": 8,
        "use_video_conditioning": False,
        "max_action_dim": 4,
        "max_state_dim": 4,
        "horizon": 15,
        "horizon_skip": 3,
    }
    kw.update(overrides)
    return PredictorConfig(**kw)


def randomize(model: torch.nn.Module, seed: int = 0, std: float = 0.2) -> torch.nn.Module:
    """Replace zero-initialized weights (adaLN, output projection) so that
    actions actually influence the output in unit tests."""
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.randn(p.shape, generator=g) * std)
    return model


@pytest.fixture
def tiny_predictor():
    from models.predictor import Predictor

    torch.manual_seed(0)
    model = randomize(Predictor(tiny_config()))
    model.eval()
    model.requires_grad_(False)
    return model
