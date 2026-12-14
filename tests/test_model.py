"""Dream equivalence, causal action conditioning, and the legacy modulation path."""

import torch

from models.dit import modulate
from models.predictor import Predictor
from tests.conftest import randomize, tiny_config


def _inputs(h=5, b=1, seed=0):
    g = torch.Generator().manual_seed(seed)
    images = torch.rand(b, h, 224, 224, 3, generator=g) * 2 - 1
    actions = torch.rand(b, h, 2, generator=g) * 2 - 1
    state = torch.rand(b, 2, generator=g) * 2 - 1
    return images, actions, state


def test_dream_matches_predict_future(tiny_predictor):
    images, actions, state = _inputs()
    am = torch.ones_like(actions, dtype=torch.bool)
    sm = torch.ones_like(state, dtype=torch.bool)
    steps = 4  # Euler branch of predict_future
    torch.manual_seed(1)
    ref = tiny_predictor.predict_future({"image": images}, actions=actions, state=state,
                                        action_mask=am, state_mask=sm, denoise_steps=steps)
    torch.manual_seed(1)
    noise = torch.randn_like(ref)
    latents = tiny_predictor.encode_history(images)
    with torch.no_grad():
        out = tiny_predictor.dream(latents, actions=actions, state=state, action_mask=am,
                                   state_mask=sm, denoise_steps=steps, noise=noise)
    assert torch.allclose(ref, out, atol=1e-5)


def _dream(model, actions, latents, state, noise):
    with torch.no_grad():
        return model.dream(latents, actions=actions, state=state, denoise_steps=2, noise=noise)


def test_causal_action_conditioning_flag():
    images, actions, state = _inputs()
    later = actions.clone()
    later[:, -1] += 0.7  # change only the last action

    for causal in (False, True):
        torch.manual_seed(0)
        model = randomize(Predictor(tiny_config(causal_action_conditioning=causal)))
        model.eval()
        latents = model.encode_history(images)
        noise = torch.randn(1, 5, latents.shape[2], latents.shape[3])
        a = _dream(model, actions, latents, state, noise)
        b = _dream(model, later, latents, state, noise)
        early_change = (a[:, :-1] - b[:, :-1]).abs().max().item()
        if causal:
            # frames 0..3 cannot depend on action 4
            assert early_change < 1e-5
        else:
            # legacy: the time-mean conditioning leaks the last action into every frame
            assert early_change > 1e-4
        assert (a[:, -1] - b[:, -1]).abs().max().item() > 1e-4


def test_modulate_legacy_path_unchanged():
    x = torch.randn(3, 7, 8)
    shift, scale = torch.randn(3, 8), torch.randn(3, 8)
    assert torch.equal(modulate(x, shift, scale), x * (1.0 + scale[:, None, :]) + shift[:, None, :])


def test_masked_flow_loss_equals_mean_without_padding():
    torch.manual_seed(0)
    model = randomize(Predictor(tiny_config()))
    images, actions, _ = _inputs(h=10, b=2)
    state = torch.rand(2, 2) * 2 - 1
    g1, g2 = torch.Generator().manual_seed(3), torch.Generator().manual_seed(3)
    t = torch.tensor([0.3, 0.7])
    pad = torch.zeros(2, 5, dtype=torch.bool)
    a = model({"image": images}, actions[:, :5], state=state, noise_generator=g1, timestep=t)
    b = model({"image": images}, actions[:, :5], state=state, noise_generator=g2, timestep=t,
              future_is_pad=pad)
    assert torch.allclose(a["flow_loss"], b["flow_loss"], atol=1e-6)
