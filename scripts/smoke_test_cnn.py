"""Smoke test for the CNN-encoder PushT predictor (CPU, random data)."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from models import Predictor, PredictorConfig


def main():
    torch.manual_seed(0)
    config = PredictorConfig(
        encoder_type="cnn",
        image_channels=8,
        cnn_base_channels=32,
        hidden_size=384,
        num_heads=6,
        num_layers=8,
        num_denoise_steps=12,
        use_video_conditioning=False,
        horizon=15,
        horizon_skip=3,
    )
    model = Predictor(config)
    n_params = sum(p.numel() for p in model.get_trainable_parameters())
    n_cnn = sum(p.numel() for p in model._image_encoder.parameters())
    print(f"trainable params: {n_params / 1e6:.2f}M (cnn: {n_cnn / 1e6:.2f}M)")

    b, h = 2, config.horizon // config.horizon_skip
    observation = {"image": torch.rand(b, 2 * h, 224, 224, 3) * 2 - 1}
    actions = torch.rand(b, h, 2)

    # Training forward + backward
    out = model(observation, actions=actions)
    losses = {k: v.item() for k, v in out.items()}
    print(f"losses: {losses}")
    assert all(torch.isfinite(v) for v in out.values()), "non-finite loss"
    out["loss"].backward()

    cnn_grads = [p.grad for p in model._image_encoder.parameters()]
    assert all(g is not None for g in cnn_grads), "CNN encoder missing grads"
    cnn_grad_norm = sum(g.norm().item() for g in cnn_grads)
    assert cnn_grad_norm > 0, "CNN encoder grads are all zero"
    print(f"cnn grad norm sum: {cnn_grad_norm:.4f}")

    dit_has_grad = any(
        p.grad is not None and p.grad.abs().sum() > 0
        for p in model._diffusion_transformer.parameters()
    )
    assert dit_has_grad, "DiT missing grads"
    print("DiT grads OK")

    # Inference with decoding
    preds = model.predict_future(
        observation, actions=actions, decode_to_images=True, denoise_steps=2
    )
    print(f"predicted images: {tuple(preds.shape)}")
    assert preds.shape == (b, h, 224, 224, 3), f"unexpected shape {preds.shape}"
    assert torch.isfinite(preds).all(), "non-finite predictions"

    # Latent-space inference
    latents = model.predict_future(observation, actions=actions, denoise_steps=2)
    print(f"predicted latents: {tuple(latents.shape)}")
    assert latents.shape == (b, h, 14 * 14, config.image_channels)

    # Latent normalization: stats initialized from the first training batch,
    # so re-encoding that batch must give ~zero-mean/unit-std latents
    enc = model._image_encoder
    assert enc.latent_stats_initialized, "latent stats not initialized"
    enc.eval()
    with torch.no_grad():
        z = enc(observation["image"])
        print(f"normalized latent mean {z.mean():.4f}, std {z.std():.4f}")
        assert z.mean().abs() < 0.1 and (z.std() - 1.0).abs() < 0.1, "latents not normalized"
        recon_rt = enc.decode(z)
        rt_err = (enc(recon_rt * 0 + observation["image"]) - z).abs().max()
        assert rt_err < 1e-4, f"encode not deterministic in eval: {rt_err}"

    print("SMOKE TEST PASSED")


if __name__ == "__main__":
    main()
