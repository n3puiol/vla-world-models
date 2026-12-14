"""
Run evaluation over many random samples and report mean metrics.

Usage:
    python scripts/evaluate_mean.py \
        --checkpoint /path/to/checkpoint.pt \
        --repo_id HuggingFaceVLA/libero \
        --image_key observation.images.image \
        [--num_samples 50] \
        [--seed 0] \
        [--horizon 15] \
        [--horizon_skip 3] \
        [--denoise_steps 20] \
        [--device cuda] \
        [--output_json eval_output/mean_metrics.json]
"""

import argparse
import json
import random
import sys
from pathlib import Path
from typing import cast

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from data.loader import LeRobotTransformed, create_lerobot_dataset, eval_dataset_kwargs
from data.utils import LeRobotDataConfig, Observation
from models import Predictor
from models.provenance import provenance  # noqa: E402

from scripts.evaluate import (
    _image_metrics,
    _latent_metrics,
    _to_uint8,
    load_model,
)


def parse_args():
    parser = argparse.ArgumentParser(
        description="Aggregate evaluation metrics over N random samples"
    )
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--repo_id", default="HuggingFaceVLA/libero")
    parser.add_argument("--image_key", default="observation.images.image")
    parser.add_argument("--action_key", default="action")
    parser.add_argument("--state_key", default="observation.state")
    parser.add_argument("--task_key", default="task")
    parser.add_argument("--num_samples", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--horizon", type=int, default=15)
    parser.add_argument("--horizon_skip", type=int, default=3)
    parser.add_argument("--denoise_steps", type=int, default=20)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--output_json", default=None,
                        help="Optional path to dump per-sample + mean metrics as JSON")
    parser.add_argument("--skip_image_metrics", action="store_true",
                        help="Skip VAE-decoded image-space metrics (latent only — much faster).")
    # Model arch overrides (used only if checkpoint has no config)
    parser.add_argument("--hidden_size", type=int, default=1024)
    parser.add_argument("--num_heads", type=int, default=16)
    parser.add_argument("--num_layers", type=int, default=24)
    parser.add_argument("--vae_repo", default="stabilityai/sd-vae-ft-mse")
    parser.add_argument("--vjepa_repo", default="facebook/vjepa2-vitl-fpc64-256")
    parser.add_argument("--encoder_type", default="vae",
                        choices=["vae", "cnn", "smolvla", "xvla", "pi05"])
    parser.add_argument("--video_encoder_type", default="vjepa2",
                        choices=["vjepa2", "dinov3"])
    parser.add_argument("--split", choices=["val", "all"], default="val",
                        help="val: sample from the checkpoint's held-out episodes (when recorded)")
    parser.add_argument("--no_ema", action="store_true",
                        help="Use raw weights even if the checkpoint contains EMA weights")
    parser.add_argument("--video_backend", default=None,
                        help="LeRobot video decode backend (e.g. pyav); default uses torchcodec")
    return parser.parse_args()


def build_dataset(args, model: Predictor | None = None) -> LeRobotTransformed:
    data_config = LeRobotDataConfig(
        repo_id=args.repo_id,
        sequence_keys=[args.action_key, args.image_key],
        image_key=args.image_key,
        action_key=args.action_key,
        state_key=args.state_key,
        task_key=args.task_key,
    )
    kwargs = eval_dataset_kwargs(model, args.repo_id, args.split) if model is not None else {"augment": False}
    return cast(
        LeRobotTransformed,
        create_lerobot_dataset(
            data_config, args.horizon, args.horizon_skip,
            video_backend=args.video_backend, **kwargs,
        ),
    )


def obs_to_batch(obs: Observation, device: torch.device) -> dict:
    return {
        "observation": {"image": obs.image.unsqueeze(0).to(device)},
        "actions": obs.action.unsqueeze(0).to(device) if obs.action is not None else None,
        "state": obs.state.unsqueeze(0).to(device) if obs.state is not None else None,
        "action_mask": obs.action_mask.unsqueeze(0).to(device) if obs.action_mask is not None else None,
        "state_mask": obs.state_mask.unsqueeze(0).to(device) if obs.state_mask is not None else None,
        "secondary_images": None,
    }


@torch.inference_mode()
def evaluate_one(model: Predictor, batch: dict, args) -> tuple[dict, dict | None]:
    """Return (latent_metrics, image_metrics_or_None) for a single sample."""
    h = args.horizon // args.horizon_skip
    observation = batch["observation"]

    gt_latents_all = model._image_encoder(observation["image"])  # [1, T_total, N, C]
    gt_latents_future = gt_latents_all[0, h: h * 2]              # [T_fut, N, C]

    pred_latents = model.predict_future(
        observation,
        actions=batch["actions"],
        state=batch["state"],
        action_mask=batch["action_mask"],
        state_mask=batch["state_mask"],
        decode_to_images=False,
        denoise_steps=args.denoise_steps,
    )  # [1, T_fut, N, C]
    pred_latents_future = pred_latents[0]

    lat_metrics = _latent_metrics(pred_latents_future.cpu(), gt_latents_future.cpu())

    img_metrics = None
    if not args.skip_image_metrics:
        gt_decoded = model._image_encoder.decode(gt_latents_all[:, h: h * 2])
        pred_decoded = model._image_encoder.decode(pred_latents)
        gt_imgs = _to_uint8(gt_decoded[0])
        pred_imgs = _to_uint8(pred_decoded[0])
        img_metrics = _image_metrics(pred_imgs, gt_imgs)

    return lat_metrics, img_metrics


def aggregate(per_sample: list[dict]) -> dict:
    """Stack [{name: [v_t0, v_t1, ...]}, ...] and return per-timestep mean+std + overall mean."""
    if not per_sample:
        return {}
    names = list(per_sample[0].keys())
    out = {}
    for name in names:
        # shape [N_samples, T]
        arr = np.array([s[name] for s in per_sample], dtype=np.float64)
        out[name] = {
            "per_timestep_mean": arr.mean(axis=0).tolist(),
            "per_timestep_std": arr.std(axis=0).tolist(),
            "overall_mean": float(arr.mean()),
            "overall_std": float(arr.std()),
        }
    return out


def print_table(title: str, agg: dict, fmt: str):
    if not agg:
        return
    T = len(next(iter(agg.values()))["per_timestep_mean"])
    header = f"{'Metric':<14}" + "".join(f"  t+{t+1:>2}" for t in range(T)) + "    Mean"
    print(f"\n=== {title} (mean over samples) ===")
    print(header)
    print("-" * len(header))
    for name, stats in agg.items():
        per_t = stats["per_timestep_mean"]
        row = f"{name:<14}" + "".join(f"  {v:{fmt}}" for v in per_t) + f"  {stats['overall_mean']:{fmt}}"
        print(row)


def main():
    args = parse_args()
    device = torch.device(args.device)

    rng = random.Random(args.seed)

    model = load_model(args, device)
    dataset = build_dataset(args, model)
    N = len(dataset)
    if args.num_samples > N:
        print(f"[!] num_samples={args.num_samples} > dataset size {N}; clamping.")
        args.num_samples = N

    indices = rng.sample(range(N), args.num_samples)
    print(f"[*] Evaluating {args.num_samples} random samples (seed={args.seed}) "
          f"from dataset of size {N}")

    lat_runs: list[dict] = []
    img_runs: list[dict] = []
    failed = 0

    for i, idx in enumerate(indices, start=1):
        try:
            obs: Observation = dataset[idx]
        except Exception as e:
            print(f"  [{i}/{args.num_samples}] idx={idx} FAILED to load: {e}")
            failed += 1
            continue

        batch = obs_to_batch(obs, device)
        try:
            lat_m, img_m = evaluate_one(model, batch, args)
        except Exception as e:
            print(f"  [{i}/{args.num_samples}] idx={idx} FAILED inference: {e}")
            failed += 1
            continue

        lat_runs.append(lat_m)
        if img_m is not None:
            img_runs.append(img_m)

        # Concise per-sample log
        lat_mse_mean = float(np.mean(lat_m["MSE"]))
        msg = f"  [{i}/{args.num_samples}] idx={idx} latent_MSE={lat_mse_mean:.4f}"
        if img_m is not None:
            msg += f" image_PSNR={float(np.mean(img_m['PSNR (dB)'])):.2f}"
        print(msg)

    if not lat_runs:
        print("[!] No successful samples; nothing to aggregate.")
        return

    lat_agg = aggregate(lat_runs)
    img_agg = aggregate(img_runs) if img_runs else {}

    print_table("Latent Space Metrics", lat_agg, fmt=".4f")
    if img_agg:
        print_table("Image Space Metrics", img_agg, fmt=".2f")

    print(f"\n[✓] Aggregated over {len(lat_runs)} samples"
          + (f" ({failed} failed)" if failed else ""))

    if args.output_json:
        out = {
            "config": {
                "checkpoint": args.checkpoint,
                "repo_id": args.repo_id,
                "num_samples_requested": args.num_samples,
                "num_samples_succeeded": len(lat_runs),
                "num_failed": failed,
                "seed": args.seed,
                "horizon": args.horizon,
                "horizon_skip": args.horizon_skip,
                "denoise_steps": args.denoise_steps,
                "indices": indices,
            },
            "latent_metrics": lat_agg,
            "image_metrics": img_agg,
            "provenance": provenance(model=model, args=args),
        }
        out_path = Path(args.output_json)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(out, indent=2))
        print(f"[✓] Wrote JSON: {out_path}")


if __name__ == "__main__":
    main()
