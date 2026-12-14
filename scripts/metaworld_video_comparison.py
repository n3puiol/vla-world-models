"""
Side-by-side video on Meta-World: live gym env (scripted expert) vs world-model dreams.

Drives a Meta-World MT1 task with its built-in scripted expert policy (the same
policies that generated lerobot/metaworld_mt50), records every rendered frame +
executed action + agent_pos, then re-dreams the future at regular anchors
(history frames + the actions that were actually executed) and stitches real vs
predicted frames into a video on the skip-3 timeline the model predicts.

Mirrors scripts/env_video_comparison.py (PushT) but for the Meta-World gym env,
and uses predict_future (the metaworld checkpoint uses VJEPA2 video conditioning,
which dream() does not support).

Rendering uses MuJoCo's EGL backend, so this must run on a GPU node, e.g.:
    srun --gres=gpu:rtx_pro_6000:1 --cpus-per-task=16 --mem=256G --time=01:00:00 \
        bash -c "... conda activate hal; \
        python scripts/metaworld_video_comparison.py --task assembly-v3 --seed 0"
"""

import argparse
import os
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
from lerobot.transforms import ImageTransforms, ImageTransformsConfig  # noqa: E402

from data.loader import LeRobotTransformed  # noqa: E402
from data.utils import LeRobotDataConfig, NormStat, NormStats  # noqa: E402
from scripts.evaluate import load_model  # noqa: E402
from scripts.refinement import ActionSpaceMapper, FrameBuffer  # noqa: E402

DEFAULT_CHECKPOINT = (
    "checkpoints/predictor_metaworld_finetune_1024_16_2026-06-16/checkpoint_latest.pt"
)
WM_DATASET = "lerobot/metaworld_mt50"
HORIZON, SKIP = 15, 3
HISTORY_OFFSETS = (-15, -12, -9, -6, -3)


def parse_args():
    p = argparse.ArgumentParser(description="Meta-World live env vs world-model video comparison")
    p.add_argument("--checkpoint", default=DEFAULT_CHECKPOINT)
    p.add_argument("--task", default="assembly-v3",
                   help="Meta-World task name (e.g. assembly-v3, basketball-v3, pick-place-v3)")
    p.add_argument("--camera", default="corner2", help="Render camera (dataset used corner2)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--denoise_steps", type=int, default=20)
    p.add_argument("--anchor_stride", type=int, default=HORIZON,
                   help="Env steps between dream anchors (15 = contiguous skip-3 timeline)")
    p.add_argument("--dream_batch", type=int, default=8,
                   help="Anchors dreamed per forward batch (bounds GPU memory)")
    p.add_argument("--fps", type=int, default=6)
    p.add_argument("--no_state", action="store_true",
                   help="Drop proprioceptive (agent_pos) state conditioning")
    p.add_argument("--no_ema", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", default="eval_output/metaworld_env_video")
    return p.parse_args()


def build_dataset(args) -> LeRobotTransformed:
    """Replica of data.loader.create_lerobot_dataset with image augmentation OFF.

    Kept for scripts that sample real episodes from the dataset (e.g.
    diag_action_conditioning.py); the live-env video path below does not use it.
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
            t / meta.fps for t in range(-args.horizon, args.horizon, args.horizon_skip)
        ],
    }
    if args.action_key in meta.features:
        delta_timestamps[args.action_key] = [
            t / meta.fps for t in range(0, args.horizon, args.horizon_skip)
        ]

    kwargs = {}
    if getattr(args, "video_backend", None) is not None:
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


def build_mapper(device: torch.device) -> ActionSpaceMapper:
    """Env action/agent_pos <-> world-model normalized space, from metaworld_mt50 stats."""
    stats = LeRobotDatasetMetadata(WM_DATASET).stats

    def to_norm_stat(s):
        return NormStat(
            mean=np.asarray(s["mean"], dtype=np.float64).flatten(),
            std=np.asarray(s["std"], dtype=np.float64).flatten(),
            min=np.asarray(s["min"], dtype=np.float64).flatten(),
            max=np.asarray(s["max"], dtype=np.float64).flatten(),
        )

    return ActionSpaceMapper(
        action_stat=to_norm_stat(stats["action"]),
        state_stat=to_norm_stat(stats["observation.state"]),
        device=device,
    )


def rollout(mw, seed: int, max_steps: int):
    """Drive the underlying Meta-World env with its scripted expert.

    The lerobot MetaworldEnv wrapper only exposes agent_pos[:4]; the scripted
    expert needs the full raw observation, so we step mw._env directly and
    replicate the wrapper's corner2 flip + agent_pos slicing. The recorded
    action is the expert's raw (pre-clip) output — exactly what the WM was
    trained on (lerobot/metaworld_mt50 action stats span well beyond [-1, 1]).
    """
    expert = mw.expert_policy
    flip = mw.camera_name == "corner2"

    def render():
        img = mw._env.render()
        return np.flip(img, (0, 1)).copy() if flip else np.asarray(img).copy()

    # lerobot 0.7.1 builds the MetaWorld env lazily (0.4.3 built it in __init__); this script
    # drives mw._env directly, so create it first
    mw._ensure_env()
    raw, _ = mw._env.reset(seed=seed)
    frames = [render()]
    states = [np.asarray(raw[:4], dtype=np.float32)]
    actions: list[np.ndarray] = []
    successes: list[bool] = []

    for _ in range(max_steps):
        action = np.asarray(expert.get_action(raw), dtype=np.float32)
        raw, _, done, truncated, info = mw._env.step(action)
        actions.append(action)
        frames.append(render())
        states.append(np.asarray(raw[:4], dtype=np.float32))
        successes.append(bool(info.get("success", 0)))
        if done or truncated or successes[-1]:
            break

    return frames, actions, states, successes


@torch.inference_mode()
def dream_anchors(model, mapper, frames, actions, states, anchors, args):
    """Batch-predict the future at every anchor; returns [n_anchors, 5, 224, 224, 3] uint8."""
    device = torch.device(args.device)
    h = HORIZON // SKIP
    preds = []
    for i in range(0, len(anchors), args.dream_batch):
        chunk = anchors[i : i + args.dream_batch]
        hist_batch, act_batch, state_batch = [], [], []
        for t in chunk:
            hist = torch.stack(
                [FrameBuffer.preprocess(frames[t + off]) for off in HISTORY_OFFSETS]
            )  # [5, 224, 224, 3]
            hist_batch.append(hist)
            a_env = torch.from_numpy(np.stack([actions[t + j] for j in range(0, HORIZON, SKIP)]))
            act_batch.append(mapper.env_to_model_action(a_env.to(device)))
            state_batch.append(mapper.env_to_model_state(torch.from_numpy(states[t]).to(device)))

        observation = {"image": torch.stack(hist_batch).to(device)}
        b = len(chunk)
        act = torch.stack(act_batch)  # [b, 5, 4]
        action_mask = torch.ones_like(act, dtype=torch.bool)
        if args.no_state:
            state, state_mask = None, None
        else:
            state = torch.stack(state_batch)  # [b, 4]
            state_mask = torch.ones_like(state, dtype=torch.bool)

        pred = model.predict_future(
            observation,
            actions=act,
            state=state,
            action_mask=action_mask,
            state_mask=state_mask,
            decode_to_images=True,
            denoise_steps=args.denoise_steps,
        )  # [b, 5, 224, 224, 3] in [-1, 1]
        preds.append(_to_uint8(pred))
    return np.concatenate(preds, axis=0)


def to_224_uint8(frame_hwc_uint8: np.ndarray) -> np.ndarray:
    """Match the model input pipeline (bilinear ->224) for the real-frame panel."""
    return _to_uint8(FrameBuffer.preprocess(frame_hwc_uint8))


def compose_frame(real, pred, task, t, dt, success) -> np.ndarray:
    """One video frame: [header | real | gap | predicted]."""
    h, w = real.shape[:2]
    gap, header = 6, 38
    canvas = Image.new("RGB", (w * 2 + gap, h + header), (255, 255, 255))
    canvas.paste(Image.fromarray(real), (0, header))
    canvas.paste(Image.fromarray(pred), (w + gap, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 4), str(task)[:60], fill=(30, 30, 30))
    tag = "  SUCCESS" if success else ""
    draw.text((4, 22), f"Real env  t={t}{tag}", fill=(40, 80, 160))
    draw.text((w + gap + 4, 22), f"World model  (+{dt} steps)", fill=(190, 60, 60))
    return np.asarray(canvas)


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # MuJoCo offscreen rendering backend — must be set before importing metaworld.
    os.environ.setdefault("MUJOCO_GL", "egl")
    os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
    # lerobot 0.7.1 has the env here, not in lerobot.envs.metaworld as in 0.4.3 (needs the metaworld package)
    from lerobot.sim.integrations.metaworld import MetaworldEnv, TASK_POLICY_MAPPING  # noqa: E402

    if args.task not in TASK_POLICY_MAPPING:
        raise ValueError(
            f"Unknown task '{args.task}'. Available: {sorted(TASK_POLICY_MAPPING)[:5]}..."
        )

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
    mapper = build_mapper(device)

    mw = MetaworldEnv(task=args.task, camera_name=args.camera, obs_type="pixels_agent_pos")
    task_desc = mw.task_description
    print(f"[*] Rolling out {args.task} ('{task_desc}') with scripted expert (seed={args.seed}) …")
    frames, actions, states, successes = rollout(mw, args.seed, args.max_steps)
    n_steps = len(actions)
    solved = any(successes)
    print(f"    {n_steps} env steps, success={solved}")

    # Anchors need a full history window behind and a full action window ahead.
    anchors = [t for t in range(HORIZON, n_steps - (HORIZON - SKIP), args.anchor_stride)]
    if not anchors:
        raise RuntimeError(f"Episode too short ({n_steps} steps) for any dream anchor")
    print(f"[*] Dreaming {len(anchors)} anchors ({args.denoise_steps} denoise steps) …")
    preds = dream_anchors(model, mapper, frames, actions, states, anchors, args)

    print("[*] Composing video …")
    video = []
    for i, t in enumerate(anchors):
        for j in range(preds.shape[1]):
            tau = t + j * SKIP
            succ = successes[min(tau, len(successes) - 1)] if successes else False
            video.append(compose_frame(
                to_224_uint8(frames[tau]), preds[i, j], task_desc, tau, j * SKIP, succ
            ))

    safe = "".join(c if c.isalnum() else "_" for c in args.task)
    video_path = out_dir / f"metaworld_{safe}_seed{args.seed}.mp4"
    imageio.mimsave(video_path, video, fps=args.fps, macro_block_size=1)
    print(f"[✓] Wrote {video_path} ({len(video)} frames @ {args.fps} fps)")
    mw.close()


if __name__ == "__main__":
    main()
