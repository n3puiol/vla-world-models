"""
Side-by-side video on LIBERO: a real demonstration episode vs world-model dreams.

LIBERO has no scripted expert policy (unlike Meta-World, whose env ships built-in
expert policies), so the "real" panel here is a recorded demonstration episode
straight from the lerobot/libero_plus dataset the model was trained on. We walk
one episode at HORIZON-step anchors and, at each anchor, re-dream the future from
the h history frames + the actions/state that were actually recorded, then stitch
real vs predicted frames into a video on the skip-3 timeline the model predicts.

Mirrors scripts/metaworld_video_comparison.py, but the live scripted-expert
rollout is replaced by a real dataset episode (the dataset frames ARE the real
env). Like the metaworld checkpoint, the libero checkpoint uses VJEPA2 video
conditioning, so we predict via predict_future (not dream()). Because the dataset
loader already normalizes actions/state into model space, no action-space mapper
is needed — we feed Observation.action / Observation.state directly.

Usage:
    python scripts/libero_video_comparison.py --episode_idx 0 \
        --checkpoint checkpoints/predictor_libero_1024_16_2026-06-17/checkpoint_latest.pt
"""

import argparse
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import imageio.v2 as imageio  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from lerobot.datasets.lerobot_dataset import LeRobotDataset, LeRobotDatasetMetadata  # noqa: E402
from lerobot.datasets.transforms import ImageTransforms, ImageTransformsConfig  # noqa: E402

from data.loader import LeRobotTransformed  # noqa: E402
from data.utils import LeRobotDataConfig, NormStats, Observation  # noqa: E402
from scripts.evaluate import load_model  # noqa: E402

DEFAULT_CHECKPOINT = (
    "checkpoints/predictor_libero_1024_16_2026-06-17/checkpoint_latest.pt"
)
WM_DATASET = "lerobot/libero_plus"
HORIZON, SKIP = 15, 3


def parse_args():
    p = argparse.ArgumentParser(description="LIBERO demo episode vs world-model video comparison")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--repo_id", default=WM_DATASET)
    p.add_argument("--image_key", default="observation.images.front")
    p.add_argument("--action_key", default="action")
    p.add_argument("--state_key", default="observation.state")
    p.add_argument("--task_key", default="task")
    p.add_argument("--episode_idx", type=int, default=0,
                   help="Which episode of the dataset to dream over")
    p.add_argument("--denoise_steps", type=int, default=20)
    p.add_argument("--anchor_stride", type=int, default=HORIZON,
                   help="Frames between dream anchors (15 = contiguous skip-3 timeline)")
    p.add_argument("--dream_batch", type=int, default=8,
                   help="Anchors dreamed per forward batch (bounds GPU memory)")
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--no_state", action="store_true",
                   help="Drop proprioceptive (observation.state) conditioning")
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--video_backend", default=None,
                   help="LeRobot video decode backend (e.g. pyav); default uses torchcodec")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", default="eval_output/libero_env_video")
    return p.parse_args()


def build_dataset(args, horizon: int, horizon_skip: int) -> LeRobotTransformed:
    """Replica of data.loader.create_lerobot_dataset with image augmentation OFF.

    Same windowing as training (image history+future on range(-h, h, skip),
    actions on range(0, h, skip), single-frame state), but no random transforms
    so the real-frame panel is faithful to the recorded demo.
    """
    data_config = LeRobotDataConfig(
        repo_id=args.repo_id,
        sequence_keys=[args.action_key, args.image_key],
        image_key=args.image_key,
        action_key=args.action_key,
        state_key=args.state_key,
        task_key=args.task_key,
    )
    meta = LeRobotDatasetMetadata(args.repo_id)
    image_transforms = ImageTransforms(ImageTransformsConfig(enable=False))

    delta_timestamps = {
        args.image_key: [
            t / meta.fps for t in range(-horizon, horizon, horizon_skip)
        ],
    }
    if args.action_key in meta.features:
        delta_timestamps[args.action_key] = [
            t / meta.fps for t in range(0, horizon, horizon_skip)
        ]

    kwargs = {}
    if args.video_backend is not None:
        kwargs["video_backend"] = args.video_backend
    dataset = LeRobotDataset(
        args.repo_id,
        image_transforms=image_transforms,
        delta_timestamps=delta_timestamps,
        **kwargs,
    )
    norm_stats = NormStats.from_dataset(dataset, data_config.obs)
    return LeRobotTransformed(dataset, data_config, norm_stats)


def _to_uint8(img: torch.Tensor) -> np.ndarray:
    """[..., H, W, 3] float in [-1, 1] -> uint8 ndarray."""
    arr = img.detach().cpu().float().numpy()
    return ((arr + 1.0) * 127.5).clip(0, 255).astype(np.uint8)


def episode_bounds(dataset: LeRobotTransformed, episode_idx: int) -> tuple[int, int]:
    """Global [from, to) frame indices of an episode."""
    episodes = dataset.dataset.meta.episodes
    n_ep = len(episodes["dataset_from_index"])
    if not (0 <= episode_idx < n_ep):
        raise ValueError(f"--episode_idx {episode_idx} out of range [0, {n_ep - 1}]")
    ep_from = int(episodes["dataset_from_index"][episode_idx])
    ep_to = int(episodes["dataset_to_index"][episode_idx])
    return ep_from, ep_to


@torch.inference_mode()
def dream_anchors(model, dataset, anchors, args, h):
    """Batch-predict the future at every anchor.

    Returns (preds, gts) each [n_anchors, h, 224, 224, 3] uint8 and the task string.
    `preds` are decoded model dreams; `gts` are the recorded future frames.
    """
    device = torch.device(args.device)
    preds, gts, task = [], [], None
    for i in range(0, len(anchors), args.dream_batch):
        chunk = anchors[i : i + args.dream_batch]
        hist_batch, gt_batch = [], []
        act_batch, act_mask_batch = [], []
        state_batch, state_mask_batch = [], []
        for t in chunk:
            obs: Observation = dataset[t]
            if task is None:
                task = obs.task if isinstance(obs.task, str) else str(obs.task)
            hist_batch.append(obs.image[:h])          # [h, 224, 224, 3]
            gt_batch.append(obs.image[h : 2 * h])     # recorded future
            act_batch.append(obs.action)              # [h, adim], normalized
            act_mask_batch.append(obs.action_mask)
            state_batch.append(obs.state)             # [sdim], normalized
            state_mask_batch.append(obs.state_mask)

        observation = {"image": torch.stack(hist_batch).to(device)}
        actions = torch.stack(act_batch).to(device)
        action_mask = torch.stack(act_mask_batch).to(device)
        if args.no_state or any(s is None for s in state_batch):
            state, state_mask = None, None
        else:
            state = torch.stack(state_batch).to(device)
            state_mask = torch.stack(state_mask_batch).to(device)

        pred = model.predict_future(
            observation,
            actions=actions,
            state=state,
            action_mask=action_mask,
            state_mask=state_mask,
            decode_to_images=True,
            denoise_steps=args.denoise_steps,
        )  # [b, h, 224, 224, 3] in [-1, 1]
        preds.append(_to_uint8(pred))
        gts.append(_to_uint8(torch.stack(gt_batch)))

    return np.concatenate(preds, axis=0), np.concatenate(gts, axis=0), task


def compose_frame(real, pred, task, frame, dt) -> np.ndarray:
    """One video frame: [header | real | gap | predicted]."""
    h, w = real.shape[:2]
    gap, header = 6, 38
    canvas = Image.new("RGB", (w * 2 + gap, h + header), (255, 255, 255))
    canvas.paste(Image.fromarray(real), (0, header))
    canvas.paste(Image.fromarray(pred), (w + gap, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), str(task)[:60], fill=(30, 30, 30))
    draw.text((4, 22), f"Real demo  frame={frame}", fill=(40, 80, 160))
    draw.text((w + gap + 4, 22), f"World model  (+{dt} steps)", fill=(190, 60, 60))
    return np.asarray(canvas)


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # load_model maps the (16 GB, optimizer-laden) checkpoint to its device arg;
    # load on CPU then move just the model to avoid a CUDA OOM spike.
    model_args = SimpleNamespace(
        checkpoint=args.checkpoint, no_ema=args.no_ema,
        hidden_size=1024, num_heads=16, num_layers=24,
        horizon=HORIZON, horizon_skip=SKIP,
        vae_repo="stabilityai/sd-vae-ft-mse",
        vjepa_repo="facebook/vjepa2-vitl-fpc64-256",
        encoder_type="vae", video_encoder_type="vjepa2",
    )
    model = load_model(model_args, torch.device("cpu")).to(device)
    model.eval()

    horizon = model.config.horizon
    skip = model.config.horizon_skip
    h = horizon // skip

    print(f"[*] Building dataset {args.repo_id} (augmentation off) …")
    dataset = build_dataset(args, horizon, skip)
    ep_from, ep_to = episode_bounds(dataset, args.episode_idx)
    ep_len = ep_to - ep_from
    print(f"    episode {args.episode_idx}: {ep_len} frames (global [{ep_from}, {ep_to}))")

    # Anchors need a full history window behind and a full future window ahead,
    # all within the episode, so successive skip-`skip` futures tile contiguously.
    anchors = list(range(ep_from + horizon, ep_to - (horizon - skip), args.anchor_stride))
    if not anchors:
        raise RuntimeError(
            f"Episode {args.episode_idx} too short ({ep_len} frames) for any dream anchor"
        )
    print(f"[*] Dreaming {len(anchors)} anchors ({args.denoise_steps} denoise steps) …")
    preds, gts, task = dream_anchors(model, dataset, anchors, args, h)
    print(f"    task: {task}")

    print("[*] Composing video …")
    video = []
    for i, t in enumerate(anchors):
        for j in range(preds.shape[1]):
            frame = t - ep_from + j * skip  # frame index within the episode
            video.append(compose_frame(gts[i, j], preds[i, j], task, frame, j * skip))

    video_path = out_dir / f"libero_ep{args.episode_idx}.mp4"
    imageio.mimsave(video_path, video, fps=args.fps, macro_block_size=1)
    print(f"[✓] Wrote {video_path} ({len(video)} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()
