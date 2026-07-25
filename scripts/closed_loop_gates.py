"""
Verification gates for the closed-loop refinement experiment (run before the
full evaluation; see scripts/closed_loop_eval.py).

Gates:
  2  domain_gap   reward estimator on real env frames vs env coverage (Pearson r)
  3  dream        differentiable dream() matches predict_future + grads are finite
  4  env_dream    dream from live env frames with executed actions, decode + compare
  5  mapper       ActionSpaceMapper round-trips and knot alignment

Usage:
    python scripts/closed_loop_gates.py --gate domain_gap --output_dir eval_output/gates
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

import gymnasium as gym  # noqa: E402
import gym_pusht  # noqa: F401, E402

from reward.latent_reward import LatentReward  # noqa: E402
from scripts.closed_loop_eval import (  # noqa: E402
    HISTORY_OFFSETS,
    build_mapper,
    load_policy,
    load_predictor,
)
from scripts.refinement import Dreamer, FrameBuffer  # noqa: E402


def make_env(max_steps=300):
    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=max_steps,
    )


def rollout_policy_frames(env, policy, preprocessor, postprocessor, seed, max_steps=300):
    """Run the baseline policy; return per-step (frame_96, coverage, action)."""
    from lerobot.envs.utils import preprocess_observation

    torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    policy.reset()
    frames, coverages, actions = [obs["pixels"].copy()], [], []
    for _ in range(max_steps):
        batch = preprocess_observation(obs)
        batch = preprocessor(batch)
        with torch.inference_mode():
            # select_action pops the (None) "action" key, stacks image
            # features, and populates the obs queues itself
            action = policy.select_action(batch)
        action = postprocessor(action.squeeze(0)).cpu().numpy()
        obs, reward, term, trunc, info = env.step(action)
        frames.append(obs["pixels"].copy())
        coverages.append(float(info.get("coverage", 0.0)))
        actions.append(action)
        if term or trunc:
            break
    return frames, coverages, actions


def gate_domain_gap(args, device):
    """Pearson r between calibrated latent reward on env frames and coverage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predictor = load_predictor(args.checkpoint, device)
    encoder = predictor._image_encoder
    reward = LatentReward(args.embeddings_dir, device)
    policy, pre, post = load_policy(args.policy_id, device)
    env = make_env()

    all_r_est, all_cov = [], []
    fig, axes = plt.subplots(args.episodes, 1, figsize=(9, 2.2 * args.episodes), squeeze=False)
    for i in range(args.episodes):
        frames, coverages, _ = rollout_policy_frames(env, policy, pre, post, seed=9100 + i)
        # frames[k+1] is the obs after step k -> aligns with coverages[k]
        sel = range(0, len(coverages), 3)
        batch = torch.stack(
            [FrameBuffer.preprocess(frames[k + 1]) for k in sel]
        ).unsqueeze(0).to(device)
        r_est = reward.frame_reward(encoder, batch)[0].cpu().numpy()
        cov = np.array([coverages[k] for k in sel])
        all_r_est.append(r_est)
        all_cov.append(cov)

        ax = axes[i, 0]
        ax.plot(list(sel), cov, label="env coverage")
        ax.plot(list(sel), r_est, label="estimated reward")
        ax.legend(fontsize=7)
        ax.set_ylabel(f"ep {i}")

    r_est = np.concatenate(all_r_est)
    cov = np.concatenate(all_cov)
    pearson = float(np.corrcoef(r_est, cov)[0, 1])

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"Gate 2 — domain gap: Pearson r = {pearson:.3f} over {args.episodes} episodes")
    fig.savefig(out / "gate2_domain_gap.png", dpi=120, bbox_inches="tight")

    print(f"\nGate 2: Pearson r (estimated reward vs coverage on env frames) = {pearson:.3f}")
    print(f"  estimated reward range: [{r_est.min():.3f}, {r_est.max():.3f}]")
    print(f"  coverage range:         [{cov.min():.3f}, {cov.max():.3f}]")
    print(f"  GATE {'PASSED' if pearson > 0.7 else 'FAILED'} (threshold 0.7)")


def gate_dream(args, device):
    """dream() consistency with predict_future + finite nonzero action grads."""
    predictor = load_predictor(args.checkpoint, device)
    h = predictor.config.horizon // predictor.config.horizon_skip
    images = torch.rand(1, h, 224, 224, 3, device=device) * 2 - 1
    actions = (torch.rand(1, h, 2, device=device) * 2 - 1)
    state = torch.rand(1, 2, device=device) * 2 - 1
    action_mask = torch.ones_like(actions, dtype=torch.bool)
    state_mask = torch.ones_like(state, dtype=torch.bool)

    latents = predictor.encode_history(images)
    n_steps = 9  # Euler branch of predict_future

    torch.manual_seed(0)
    ref = predictor.predict_future(
        {"image": images}, actions=actions, state=state,
        action_mask=action_mask, state_mask=state_mask, denoise_steps=n_steps,
    )
    torch.manual_seed(0)
    with torch.no_grad():
        noise = torch.randn_like(ref)
        out = predictor.dream(
            latents, actions=actions, state=state, action_mask=action_mask,
            state_mask=state_mask, denoise_steps=n_steps, noise=noise,
        )
    mse = (ref - out).pow(2).mean().item()
    print(f"Gate 3a: dream vs predict_future MSE = {mse:.2e} "
          f"({'PASSED' if mse < 1e-8 else 'FAILED'})")

    # Gradient check at the experiment's denoise_steps, with checkpointing
    reward = LatentReward(args.embeddings_dir, device)
    for ckpting in (True, False):
        torch.cuda.reset_peak_memory_stats()
        a = actions.clone().requires_grad_(True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            dreamed = predictor.dream(
                latents, actions=a, state=state,
                action_mask=torch.ones_like(a, dtype=torch.bool),
                state_mask=state_mask,
                denoise_steps=args.denoise_steps, use_grad_checkpointing=ckpting,
            )
        r = reward.calibrated(dreamed[:, -1]).mean()
        r.backward()
        g = a.grad
        peak_gb = torch.cuda.max_memory_allocated() / 1e9
        ok = g is not None and torch.isfinite(g).all() and g.abs().max() > 0
        print(f"Gate 3b (ckpt={ckpting}): grad finite/nonzero={bool(ok)} "
              f"|grad|max={g.abs().max().item():.2e} peak_mem={peak_gb:.2f} GB "
              f"({'PASSED' if ok else 'FAILED'})")


def gate_env_dream(args, device):
    """Dream from live env frames with executed actions; decode and compare."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    predictor = load_predictor(args.checkpoint, device)
    reward = LatentReward(args.embeddings_dir, device)
    policy, pre, post = load_policy(args.policy_id, device)
    mapper = build_mapper(device)
    env = make_env()

    frames, coverages, actions = rollout_policy_frames(env, policy, pre, post, seed=9200)
    t = min(120, len(actions) - 16)  # a mid-episode anchor
    fb = FrameBuffer(HISTORY_OFFSETS, device)
    fb.reset(frames[0])
    for k in range(1, t + 1):
        fb.push(frames[k])

    skip = predictor.config.horizon_skip
    h = predictor.config.horizon // predictor.config.horizon_skip
    executed = torch.tensor(
        np.stack([actions[t + skip * j] for j in range(h)]), dtype=torch.float32
    )
    model_actions = mapper.env_to_model_action(executed).unsqueeze(0)
    state_norm = mapper.env_to_model_state(
        torch.tensor(actions[t - 1] if t > 0 else [256.0, 256.0], dtype=torch.float32)
    ).unsqueeze(0)

    latents_hist = predictor.encode_history(fb.history())
    torch.manual_seed(0)
    with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
        dreamed = predictor.dream(
            latents_hist, actions=model_actions, state=state_norm,
            action_mask=torch.ones_like(model_actions, dtype=torch.bool),
            state_mask=torch.ones_like(state_norm, dtype=torch.bool),
            denoise_steps=args.denoise_steps,
        )
    decoded = predictor._image_encoder.decode(dreamed.float())[0]  # [h, 224, 224, 3]
    r_dream = reward.calibrated(dreamed.float()[0]).cpu().numpy()

    real = [FrameBuffer.preprocess(frames[t + 1 + skip * j]) for j in range(h)]
    fig, axes = plt.subplots(2, h, figsize=(2.2 * h, 4.6))
    for j in range(h):
        axes[0, j].imshow(((real[j].numpy() + 1) / 2).clip(0, 1))
        axes[0, j].set_title(f"real t+{1 + skip * j}", fontsize=8)
        axes[1, j].imshow(((decoded[j].cpu().numpy() + 1) / 2).clip(0, 1))
        axes[1, j].set_title(f"dream r={r_dream[j]:.2f}", fontsize=8)
        axes[0, j].axis("off")
        axes[1, j].axis("off")

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    fig.suptitle(f"Gate 4 — dream from env frames (anchor step {t}, coverage {coverages[t]:.2f})")
    fig.savefig(out / "gate4_env_dream.png", dpi=120, bbox_inches="tight")

    real_latents = predictor.encode_history(torch.stack(real).unsqueeze(0).to(device))
    cos = torch.nn.functional.cosine_similarity(
        dreamed.float().flatten(2), real_latents.flatten(2), dim=-1
    ).mean().item()
    print(f"Gate 4: latent cosine sim (dreamed vs realized) = {cos:.3f}")
    print(f"  dreamed-frame rewards: {np.round(r_dream, 3).tolist()}")
    print(f"  saved {out / 'gate4_env_dream.png'} — inspect visually")


def gate_mapper(args, device):
    """ActionSpaceMapper round-trips and normalization equivalence."""
    mapper = build_mapper(device)

    x = torch.rand(100, 2, device=device) * 512.0
    rt = mapper.model_to_env_action(mapper.env_to_model_action(x))
    err = (x - rt).abs().max().item()
    print(f"Gate 5a: env->model->env round-trip max err = {err:.2e} px "
          f"({'PASSED' if err < 1e-3 else 'FAILED'})")

    # Equivalence with the training-time normalizer (Observation._normalize)
    from data.utils import Observation
    from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata
    from scripts.closed_loop_eval import WM_DATASET
    from data.utils import NormStat

    stats = LeRobotDatasetMetadata(WM_DATASET).stats["action"]
    stat = NormStat(
        mean=np.asarray(stats["mean"]).flatten(),
        std=np.asarray(stats["std"]).flatten(),
        min=np.asarray(stats["min"]).flatten(),
        max=np.asarray(stats["max"]).flatten(),
    )
    ref = Observation._normalize(x.cpu(), stat)
    ours = mapper.env_to_model_action(x).cpu()
    err = (ref - ours).abs().max().item()
    print(f"Gate 5b: mapper vs Observation._normalize max err = {err:.2e} "
          f"({'PASSED' if err < 1e-5 else 'FAILED'})")

    policy, pre, post = load_policy(args.policy_id, device)
    n_obs = policy.config.n_obs_steps
    knots = [n_obs - 1 + 3 * j for j in range(5)]
    print(f"Gate 5c: n_obs_steps={n_obs} -> knot indices {knots} "
          f"(horizon {policy.config.horizon}, executed window "
          f"[{n_obs - 1}:{n_obs - 1 + policy.config.n_action_steps}])")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=["domain_gap", "dream", "env_dream", "mapper"],
                        required=True)
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/predictor_pusht_1024_48_2026-04-20/checkpoint_46000.pt")
    parser.add_argument("--policy_id", type=str, default="lerobot/diffusion_pusht")
    parser.add_argument("--embeddings_dir", type=str, default="embeddings/pusht")
    parser.add_argument("--denoise_steps", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--output_dir", type=str, default="eval_output/closed_loop/gates")
    args = parser.parse_args()

    device = torch.device("cuda")
    {
        "domain_gap": gate_domain_gap,
        "dream": gate_dream,
        "env_dream": gate_env_dream,
        "mapper": gate_mapper,
    }[args.gate](args, device)


if __name__ == "__main__":
    main()
