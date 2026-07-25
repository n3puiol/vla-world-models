"""
Is action conditioning actually doing anything?

For each dataset sample we encode the history ONCE (the frozen VAE+VJEPA2
encoders are identical across action inputs) and then run the flow-matching
denoiser under four action conditions, all sharing the SAME initial noise so the
only thing that varies is the action token:

    correct   the real recorded actions
    null      the trained "no action" token (actions=None path)
    shuffled  the real actions in reversed temporal order (same marginal, wrong sequence)
    random    uniform actions in [-1, 1]

Two questions, two measurements:

1. SENSITIVITY — does the prediction move when actions change?
   We compare each condition's predicted future latents to the `correct`
   prediction (same noise), and compare that against the NOISE FLOOR: how much
   the `correct` prediction moves when we only change the noise seed. If the
   action-swap divergence is well above the noise floor, the action token has
   real causal influence on the output.

2. CORRECTNESS — do the right actions predict the real future better?
   We compare each condition's predicted latents to the ground-truth future
   latents. If conditioning is meaningful, `correct` should have the lowest
   error.

A qualitative decoded panel (GT vs correct vs random) is saved for sample 0.

Usage:
    python scripts/test_action_conditioning.py \
        --checkpoint checkpoints/predictor_metaworld_finetune_1024_16_2026-06-16/checkpoint_latest.pt \
        --num_samples 6 --denoise_steps 8 --output_dir eval_output/action_cond
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from PIL import Image, ImageDraw  # noqa: E402

from data.utils import Observation  # noqa: E402
from scripts.evaluate import load_model  # noqa: E402
from scripts.metaworld_video_comparison import DEFAULT_CHECKPOINT, build_dataset, _to_uint8  # noqa: E402

CONDITIONS = ["correct", "null", "shuffled", "random"]


def parse_args():
    p = argparse.ArgumentParser(description="Test whether action conditioning influences predictions")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--repo_id", default="lerobot/metaworld_mt50")
    p.add_argument("--image_key", default="observation.image")
    p.add_argument("--action_key", default="action")
    p.add_argument("--state_key", default="observation.state")
    p.add_argument("--task_key", default="task")
    p.add_argument("--num_samples", type=int, default=6)
    p.add_argument("--stride", type=int, default=523,
                   help="Gap between sampled global indices (spread across episodes/tasks)")
    p.add_argument("--horizon", type=int, default=15)
    p.add_argument("--horizon_skip", type=int, default=3)
    p.add_argument("--denoise_steps", type=int, default=8)
    p.add_argument("--no_state", action="store_true",
                   help="Drop proprioceptive state (Meta-World finetune is image+action)")
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--video_backend", default=None)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", default="eval_output/action_cond")
    return p.parse_args()


@torch.inference_mode()
def denoise(model, image_features, video_features, action_features, state_features,
            noise, num_steps):
    """Flow-matching integration with precomputed embeddings and fixed noise.

    Faithful copy of Predictor.predict_future's loop (Heun >=10 steps, else
    Euler), but the expensive image/video encoding is hoisted out so it can be
    shared across action conditions.
    """
    h = noise.shape[1]
    image_history = image_features[:, :h]
    x_t = noise.clone()

    step_size = 1.0 / num_steps
    timesteps = torch.linspace(0.0, 1.0 - step_size, num_steps, device=x_t.device)
    t_min, t_max = model._TIMESTEP_MIN, model._TIMESTEP_MAX
    eval_t = timesteps.clamp(t_min, t_max)
    eval_t_next = (timesteps + step_size).clamp(t_min, t_max)
    b = x_t.shape[0]
    use_heun = num_steps >= 10

    def v(x, t):
        return model._diffusion_transformer(
            x_image_noisy=x, image_history=image_history, video_history=video_features,
            action_tokens=action_features, state_tokens=state_features,
            timestep=t.unsqueeze(0).expand(b), secondary_image_histories=None,
        )

    for i in range(num_steps):
        if use_heun:
            k1 = v(x_t, eval_t[i])
            k2 = v(x_t + k1 * step_size, eval_t_next[i])
            x_t = x_t + (k1 + k2) * (step_size / 2.0)
        else:
            x_t = x_t + v(x_t, eval_t[i]) * step_size
    return x_t


def action_features_for(model, cond, obs, b, h, device):
    """Build the [b, h, hidden] action tokens for a given condition."""
    if cond == "null":
        return model._null_action.expand(b, h, -1)
    actions = obs.action.unsqueeze(0).to(device)            # [1, h, adim], normalized [-1,1]
    mask = obs.action_mask.unsqueeze(0).to(device)
    if cond == "shuffled":
        actions = actions.flip(1)                            # reverse temporal order
    elif cond == "random":
        actions = torch.empty_like(actions).uniform_(-1.0, 1.0)
    return model._embed_actions(actions, mask)


def state_features_for(model, obs, b, no_state, device):
    if no_state or obs.state is None:
        return model._null_state.expand(b, 1, -1)
    return model._embed_state(
        obs.state.unsqueeze(0).to(device), obs.state_mask.unsqueeze(0).to(device)
    )


def mse(a, b):
    return torch.mean((a.float() - b.float()) ** 2).item()


@torch.inference_mode()
def save_panel(model, image_features, video_features, state_features, noise,
               obs, h, num_steps, device, path):
    """Decode GT future, correct-action and random-action predictions to a panel."""
    gt_imgs = _to_uint8(obs.image[h:2 * h])                  # [h, 224, 224, 3]
    rows = [("Ground truth", gt_imgs)]
    for cond in ("correct", "random"):
        af = action_features_for(model, cond, obs, 1, h, device)
        lat = denoise(model, image_features, video_features, af, state_features, noise, num_steps)
        rows.append((cond, _to_uint8(model._image_encoder.decode(lat)[0])))

    H, W = 224, 224
    label_w, gap = 110, 4
    canvas = Image.new("RGB", (label_w + h * (W + gap), len(rows) * (H + gap)), (255, 255, 255))
    draw = ImageDraw.Draw(canvas)
    for r, (name, imgs) in enumerate(rows):
        y = r * (H + gap)
        draw.text((6, y + H // 2), name, fill=(20, 20, 20))
        for j in range(h):
            canvas.paste(Image.fromarray(imgs[j]), (label_w + j * (W + gap), y))
    canvas.save(path)


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    h = args.horizon // args.horizon_skip

    model_args = SimpleNamespace(
        checkpoint=args.checkpoint, no_ema=args.no_ema,
        hidden_size=1024, num_heads=16, num_layers=24,
        horizon=args.horizon, horizon_skip=args.horizon_skip,
        vae_repo="stabilityai/sd-vae-ft-mse",
        vjepa_repo="facebook/vjepa2-vitl-fpc64-256",
        encoder_type="vae", video_encoder_type="vjepa2",
    )
    # Load on CPU first (the full checkpoint carries optimizer state — mapping it
    # straight to CUDA spikes ~16 GB), then move just the model.
    model = load_model(model_args, torch.device("cpu")).to(device)
    model.eval()

    dataset = build_dataset(args)
    n = len(dataset)
    indices = [(i * args.stride) % n for i in range(args.num_samples)]

    # Per-sample, per-condition accumulators
    mse_to_gt = {c: [] for c in CONDITIONS}
    div_from_correct = {c: [] for c in CONDITIONS if c != "correct"}
    noise_floor = []
    tasks = []

    for si, idx in enumerate(indices):
        obs: Observation = dataset[idx]
        tasks.append(obs.task if isinstance(obs.task, str) else str(obs.task))
        images = obs.image.unsqueeze(0).to(device)           # [1, 2h, 224, 224, 3]

        image_features, video_features, _ = model.embed_observations({"image": images}, h)
        gt_future_latents = image_features[:, h:2 * h]        # encoder latents of the real future
        b = 1
        _, _, N, C = image_features.shape

        state_features = state_features_for(model, obs, b, args.no_state, device)

        # Two independent noise draws; noise0 is shared across all conditions,
        # noise1 (with correct actions) measures the noise-only floor.
        g0 = torch.Generator(device=device).manual_seed(1234 + si)
        g1 = torch.Generator(device=device).manual_seed(9876 + si)
        noise0 = torch.randn(b, h, N, C, generator=g0, device=device)
        noise1 = torch.randn(b, h, N, C, generator=g1, device=device)

        preds = {}
        for cond in CONDITIONS:
            af = action_features_for(model, cond, obs, b, h, device)
            preds[cond] = denoise(model, image_features, video_features, af,
                                  state_features, noise0, args.denoise_steps)
            mse_to_gt[cond].append(mse(preds[cond], gt_future_latents))

        for cond in div_from_correct:
            div_from_correct[cond].append(mse(preds[cond], preds["correct"]))

        # noise floor: correct actions, different noise
        af_correct = action_features_for(model, "correct", obs, b, h, device)
        pred_correct_n1 = denoise(model, image_features, video_features, af_correct,
                                  state_features, noise1, args.denoise_steps)
        noise_floor.append(mse(pred_correct_n1, preds["correct"]))

        if si == 0:
            save_panel(model, image_features, video_features, state_features, noise0,
                       obs, h, args.denoise_steps, device, out_dir / "panel_sample0.png")

        print(f"  sample {si + 1}/{len(indices)} (idx {idx}) done — "
              f"task: {tasks[-1][:40]}", flush=True)

    def stat(xs):
        a = np.asarray(xs)
        return a.mean(), a.std()

    nf_mean, nf_std = stat(noise_floor)

    print("\n" + "=" * 72)
    print(f"ACTION CONDITIONING TEST  ({len(indices)} samples, "
          f"{args.denoise_steps} denoise steps, latent-space MSE)")
    print("=" * 72)
    print(f"\nNoise floor (correct actions, two noise seeds): "
          f"{nf_mean:.5f} ± {nf_std:.5f}")
    print("  -> divergence attributable to noise alone; the bar to beat.\n")

    print(f"{'condition':<10} {'MSE-to-GT':>16} {'div-from-correct':>20} {'div / noisefloor':>18}")
    print("-" * 72)
    for cond in CONDITIONS:
        gt_m, gt_s = stat(mse_to_gt[cond])
        if cond == "correct":
            print(f"{cond:<10} {gt_m:>9.5f}±{gt_s:<5.4f} {'(reference)':>20} {'-':>18}")
        else:
            d_m, d_s = stat(div_from_correct[cond])
            ratio = d_m / nf_mean if nf_mean > 0 else float("inf")
            print(f"{cond:<10} {gt_m:>9.5f}±{gt_s:<5.4f} {d_m:>13.5f}±{d_s:<5.4f} {ratio:>17.2f}x")

    # Verdict.
    #
    # The `null` condition is a poor sensitivity probe: the model was trained
    # with actions always present, so the learned null token is out-of-
    # distribution and produces garbage regardless of whether the model reads
    # action *content*. The meaningful question is whether swapping CONTENT
    # (correct -> shuffled / random, all valid in-distribution actions) moves
    # the prediction more than re-rolling the noise does. We judge on that.
    correct_gt = np.mean(mse_to_gt["correct"])
    null_gt = np.mean(mse_to_gt["null"])
    rand_gt = np.mean(mse_to_gt["random"])
    shuf_gt = np.mean(mse_to_gt["shuffled"])
    content_div_ratio = max(
        np.mean(div_from_correct["random"]) / nf_mean,
        np.mean(div_from_correct["shuffled"]) / nf_mean,
    ) if nf_mean > 0 else float("inf")
    null_div_ratio = np.mean(div_from_correct["null"]) / nf_mean if nf_mean > 0 else float("inf")

    print("\n" + "-" * 72)
    present = null_div_ratio > 1.5  # does removing the action token change anything?
    content_sensitive = content_div_ratio > 1.0  # do WRONG-vs-RIGHT actions matter?
    helpful = correct_gt < min(shuf_gt, rand_gt)  # do RIGHT actions track GT best?
    print("VERDICT")
    print(f"  presence    : dropping the action token moves the prediction "
          f"{null_div_ratio:.1f}x vs noise -> {'token is used' if present else 'token ignored'}")
    print(f"  content     : wrong-vs-right actions move the prediction "
          f"{content_div_ratio:.2f}x vs noise -> "
          f"{'CONTENT MATTERS' if content_sensitive else 'CONTENT IGNORED'}")
    print(f"  correctness : correct-action error {correct_gt:.5f} vs "
          f"shuffled {shuf_gt:.5f} / random {rand_gt:.5f} "
          f"-> {'correct is best' if helpful else 'NOT better than wrong actions'}")
    if content_sensitive and helpful:
        print("  => Action conditioning is working: the model reads action content.")
    elif present:
        print("  => Action token is wired in but its CONTENT is largely ignored — the model "
              "extrapolates the video and predicts ~the same future for any valid actions. "
              "Planning/refinement over actions cannot steer this dream.")
    else:
        print("  => Action conditioning appears inert (predictions barely move with actions).")
    print("=" * 72)
    print(f"\nQualitative panel: {out_dir / 'panel_sample0.png'}")


if __name__ == "__main__":
    main()
