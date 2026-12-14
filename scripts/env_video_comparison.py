"""
Side-by-side video: real gym-pusht rollout vs world-model dreams.

Drives PushT with the pretrained lerobot/diffusion_pusht policy, records all
frames and executed actions, then re-dreams the future at regular anchors
(history frames + the actions that were actually executed) and stitches real
vs predicted frames into a video on the skip-3 timeline the model predicts.

Usage:
    python scripts/env_video_comparison.py \
        --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt \
        --seed 9000 --output_dir eval_output/env_video
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).parent.parent))

import gymnasium as gym  # noqa: E402
import gym_pusht  # noqa: F401, E402
import imageio.v2 as imageio  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from lerobot.envs.utils import preprocess_observation  # noqa: E402
from lerobot.policies.utils import populate_queues  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES  # noqa: E402

from models.config import action_offsets, future_offsets, history_offsets  # noqa: E402
from scripts.closed_loop_eval import (  # noqa: E402
    build_mapper,
    generate_full_chunk,
    load_policy,
    load_predictor,
)
from scripts.refinement import FrameBuffer  # noqa: E402

# Legacy layout, used only for the CLI default of --anchor_stride; the frame
# and action offsets are read from the checkpoint config
HORIZON = 15


def parse_args():
    p = argparse.ArgumentParser(description="Real-env vs world-model video comparison")
    p.add_argument("--checkpoint", required=True)
    p.add_argument("--seed", type=int, default=9000)
    p.add_argument("--max_steps", type=int, default=300)
    p.add_argument("--denoise_steps", type=int, default=20)
    p.add_argument("--anchor_stride", type=int, default=HORIZON,
                   help="Env steps between dream anchors (15 = contiguous skip-3 timeline)")
    p.add_argument("--fps", type=int, default=3,
                   help="Video fps (skip-3 frames at 10 Hz control = 3.33 real-time)")
    p.add_argument("--weights", choices=["auto", "ema", "raw"], default="auto")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--output_dir", default="eval_output/env_video")
    return p.parse_args()


@torch.no_grad()
def rollout(env, policy, preprocessor, postprocessor, seed, max_steps, device):
    """Run one policy-driven episode; return per-step frames/actions/states."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    policy.reset()

    n_act = policy.config.n_action_steps
    chunk_start = policy.config.n_obs_steps - 1

    frames = [np.asarray(obs["pixels"])]
    states = [np.asarray(obs["agent_pos"], dtype=np.float32)]
    actions: list[np.ndarray] = []
    coverages: list[float] = []
    queue: list[np.ndarray] = []

    for _ in range(max_steps):
        batch = preprocess_observation(obs)
        batch = preprocessor(batch)
        # Keep observation keys only (the "action": None entry would poison the queues)
        batch = {k: v for k, v in batch.items() if k.startswith("observation")}
        if policy.config.image_features:
            batch[OBS_IMAGES] = torch.stack(
                [batch[key] for key in policy.config.image_features], dim=-4
            )
        policy._queues = populate_queues(policy._queues, batch)

        if not queue:
            chunk = generate_full_chunk(policy, postprocessor, gen).to(device)
            queue = list(chunk[chunk_start : chunk_start + n_act].cpu().numpy())

        action = queue.pop(0)
        obs, _, terminated, truncated, info = env.step(action)
        actions.append(np.asarray(action, dtype=np.float32))
        frames.append(np.asarray(obs["pixels"]))
        states.append(np.asarray(obs["agent_pos"], dtype=np.float32))
        coverages.append(float(info.get("coverage", 0.0)))
        if terminated or truncated:
            break

    return frames, actions, states, coverages


@torch.no_grad()
def dream_anchors(model, mapper, frames, actions, states, anchors, args):
    """Batch-predict the future at every anchor; returns [B, 5, 224, 224, 3] uint8."""
    device = torch.device(args.device)
    hist_offs, act_offs = history_offsets(model.config), action_offsets(model.config)
    hist_batch, act_batch, state_batch = [], [], []
    for t in anchors:
        hist = torch.stack(
            [FrameBuffer.preprocess(frames[max(0, t + off)]) for off in hist_offs]
        )  # [5, 224, 224, 3]
        hist_batch.append(hist)
        a_env = torch.from_numpy(np.stack([actions[t + a] for a in act_offs]))
        act_batch.append(mapper.env_to_model_action(a_env.to(device)))
        state_batch.append(mapper.env_to_model_state(torch.from_numpy(states[t]).to(device)))

    observation = {"image": torch.stack(hist_batch).to(device)}
    pred = model.predict_future(
        observation,
        actions=torch.stack(act_batch),
        state=torch.stack(state_batch),
        decode_to_images=True,
        denoise_steps=args.denoise_steps,
    )  # [B, 5, 224, 224, 3] in [-1, 1]
    pred = ((pred.float().cpu().numpy() + 1.0) * 127.5).clip(0, 255).astype(np.uint8)
    return pred


def to_224_uint8(frame_hwc_uint8: np.ndarray) -> np.ndarray:
    """Match the model input pipeline (bilinear 96->224) for the real-frame panel."""
    x = (FrameBuffer.preprocess(frame_hwc_uint8).numpy() + 1.0) * 127.5
    return x.clip(0, 255).astype(np.uint8)


def compose_frame(real: np.ndarray, pred: np.ndarray, t: int, dt: int, coverage: float) -> np.ndarray:
    """One video frame: [header | real | gap | predicted]."""
    h, w = real.shape[:2]
    gap, header = 6, 26
    canvas = Image.new("RGB", (w * 2 + gap, h + header), (255, 255, 255))
    canvas.paste(Image.fromarray(real), (0, header))
    canvas.paste(Image.fromarray(pred), (w + gap, header))
    draw = ImageDraw.Draw(canvas)
    draw.text((4, 6), f"Real env  t={t}  cov={coverage:.2f}", fill=(40, 80, 160))
    draw.text((w + gap + 4, 6), f"World model  (+{dt} steps ahead)", fill=(190, 60, 60))
    return np.asarray(canvas)


def main():
    args = parse_args()
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    use_ema = {"auto": None, "ema": True, "raw": False}[args.weights]
    model = load_predictor(args.checkpoint, device, use_ema=use_ema)
    policy, preprocessor, postprocessor = load_policy("lerobot/diffusion_pusht", device)
    mapper = build_mapper(device, model)
    hist_offs, fut_offs, act_offs = (
        history_offsets(model.config), future_offsets(model.config), action_offsets(model.config)
    )

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=args.max_steps,
    )

    print(f"[*] Rolling out episode (seed={args.seed}) …")
    frames, actions, states, coverages = rollout(
        env, policy, preprocessor, postprocessor, args.seed, args.max_steps, device
    )
    n_steps = len(actions)
    print(f"    {n_steps} env steps, final coverage {coverages[-1]:.3f}, "
          f"max coverage {max(coverages):.3f}")

    # Anchors need full history behind them and a full action window ahead
    anchors = list(range(-hist_offs[0], n_steps - max(act_offs[-1], fut_offs[-1]), args.anchor_stride))
    if not anchors:
        raise RuntimeError(f"Episode too short ({n_steps} steps) for any dream anchor")
    print(f"[*] Dreaming {len(anchors)} anchors ({args.denoise_steps} denoise steps) …")
    preds = dream_anchors(model, mapper, frames, actions, states, anchors, args)

    print("[*] Composing video …")
    video = []
    for i, t in enumerate(anchors):
        for j in range(preds.shape[1]):
            tau = t + fut_offs[j]
            video.append(compose_frame(
                to_224_uint8(frames[tau]), preds[i, j], tau, fut_offs[j],
                coverages[min(tau, len(coverages) - 1)],
            ))

    video_path = out_dir / f"pusht_env_vs_model_seed{args.seed}.mp4"
    imageio.mimsave(video_path, video, fps=args.fps, macro_block_size=1)
    print(f"[✓] Wrote {video_path} ({len(video)} frames @ {args.fps} fps)")


if __name__ == "__main__":
    main()
