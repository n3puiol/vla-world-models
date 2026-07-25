"""
Closed-loop evaluation of the planning-and-refinement loop (Algorithm 1) on PushT.

Conditions:
- baseline:  pretrained lerobot/diffusion_pusht Diffusion Policy, executed as-is
- refine:    before executing each action chunk, dream the future with the
             world model, estimate reward, and if reward < theta do K gradient
             ascent steps on the action knots (Algorithm 1)
- best_of_n: sampling ablation — perturb the chunk N times, dream all in one
             batch, execute the highest-reward candidate

Episodes are seeded seed_base + i so all conditions share initial states for
paired comparison (exact McNemar in scripts/analyze_closed_loop.py).

Usage:
    python scripts/closed_loop_eval.py --condition refine --num_episodes 300 \
        --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt \
        --embeddings_dir embeddings/pusht_env_384_32 \
        --output_dir eval_output/closed_loop/refine
"""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

import gymnasium as gym  # noqa: E402
import gym_pusht  # noqa: F401, E402

from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata  # noqa: E402
from lerobot.envs.utils import preprocess_observation  # noqa: E402
from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy  # noqa: E402
from lerobot.policies.factory import make_pre_post_processors  # noqa: E402
from lerobot.policies.utils import populate_queues  # noqa: E402
from lerobot.utils.constants import OBS_IMAGES, OBS_STATE  # noqa: E402

from data.utils import NormStat  # noqa: E402
from models import Predictor, PredictorConfig  # noqa: E402
from reward.latent_reward import LatentReward  # noqa: E402
from scripts.refinement import (  # noqa: E402
    ActionSpaceMapper,
    Dreamer,
    FrameBuffer,
    refine_best_of_n,
    refine_gradient,
)

# The pretrained lerobot/diffusion_pusht checkpoint normalized images with
# ImageNet statistics (stored as normalize_inputs buffers in its safetensors),
# not with the lerobot/pusht dataset image stats — override accordingly.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

WM_DATASET = "n3puiol/pusht_synthetic_10k_lerobotv3"
HISTORY_OFFSETS = (-15, -12, -9, -6, -3)


def load_predictor(checkpoint_path: str, device: torch.device) -> Predictor:
    import dataclasses

    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False, mmap=True)
    mc = ckpt["config"]["model_config"]
    # Rebuild the config exactly as trained (covers encoder-specific fields
    # like cnn_base_channels); device/dtype are runtime concerns, not config
    field_names = {f.name for f in dataclasses.fields(PredictorConfig)} - {"device", "dtype"}
    config = PredictorConfig(**{k: v for k, v in mc.items() if k in field_names})
    model = Predictor(config).to(device)
    model.eval()
    state_dict = {
        (k[len("_orig_mod."):] if k.startswith("_orig_mod.") else k): v
        for k, v in ckpt["model_state_dict"].items()
    }
    missing, unexpected = model.load_state_dict(state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys: {unexpected}")
    model.requires_grad_(False)
    print(f"[predictor] step={ckpt.get('step')} hidden={config.hidden_size} "
          f"layers={config.num_layers} missing_keys={len(missing)}")
    return model


def load_policy(policy_id: str, device: torch.device):
    policy = DiffusionPolicy.from_pretrained(policy_id)
    policy.eval().to(device)

    stats = LeRobotDatasetMetadata("lerobot/pusht").stats
    stats["observation.image"]["mean"] = _IMAGENET_MEAN
    stats["observation.image"]["std"] = _IMAGENET_STD
    preprocessor, postprocessor = make_pre_post_processors(
        policy.config,
        dataset_stats=stats,
        preprocessor_overrides={"device_processor": {"device": str(device)}},
    )
    return policy, preprocessor, postprocessor


def build_mapper(device: torch.device) -> ActionSpaceMapper:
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


def generate_full_chunk(policy, postprocessor, generator: torch.Generator) -> torch.Tensor:
    """Sample the policy's full `horizon`-length action sequence in env units.

    Mirrors DiffusionPolicy.predict_action_chunk / generate_actions but skips
    the [start:start+n_action_steps] slice so the refinement loop sees the
    whole horizon (the world-model knots extend past the executed window).

    The dedicated generator keeps the policy's diffusion noise stream
    identical across conditions: refinement draws (dream noise, candidate
    perturbations) consume the global RNG, which would otherwise desync the
    policy's noise from the baseline run even when no refinement is accepted.
    """
    stacked = {
        k: torch.stack(list(policy._queues[k]), dim=1)
        for k in (OBS_STATE, OBS_IMAGES)
        if k in policy._queues
    }
    with torch.no_grad():
        global_cond = policy.diffusion._prepare_global_conditioning(stacked)
        seq_norm = policy.diffusion.conditional_sample(
            1, global_cond=global_cond, generator=generator
        )  # [1, T, 2]
    seq_env = postprocessor(seq_norm.squeeze(0))  # unnormalize, T as batch dim
    return seq_env.float()


def run_episode(
    env,
    policy,
    preprocessor,
    postprocessor,
    seed: int,
    args,
    refine_ctx: dict | None,
    collect_viz: bool = False,
) -> dict:
    torch.manual_seed(seed)
    np.random.seed(seed)
    policy_generator = torch.Generator(device=args.device)
    policy_generator.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    policy.reset()

    if refine_ctx is not None:
        refine_ctx["frame_buffer"].reset(obs["pixels"])

    n_obs_steps = policy.config.n_obs_steps
    n_action_steps = policy.config.n_action_steps
    chunk_start = n_obs_steps - 1
    skip = args.horizon_skip
    knot_indices = [chunk_start + skip * j for j in range(args.num_knots)]

    action_queue: list[np.ndarray] = []
    success = False
    max_coverage = 0.0
    coverages = []
    chunk_stats = []
    viz_chunks = []
    base_latency = []
    cooldown_left = 0
    n_cooldown_skips = 0

    for step in range(args.max_steps):
        batch = preprocess_observation(obs)
        batch = preprocessor(batch)
        # Keep observation keys only: the preprocessor emits a transition-shaped
        # dict whose "action": None entry would poison the policy's action queue
        batch = {k: v for k, v in batch.items() if k.startswith("observation")}
        if policy.config.image_features:
            batch[OBS_IMAGES] = torch.stack(
                [batch[key] for key in policy.config.image_features], dim=-4
            )
        policy._queues = populate_queues(policy._queues, batch)

        if not action_queue:
            t0 = time.perf_counter()
            chunk_env = generate_full_chunk(policy, postprocessor, policy_generator).to(args.device)
            base_latency.append(time.perf_counter() - t0)

            # Cooldown: after an accepted refinement, give the policy a few
            # chunks to execute before intervening again — repeated back-to-back
            # interventions were the failure mode in regressed pilot episodes
            if refine_ctx is not None and cooldown_left > 0:
                cooldown_left -= 1
                n_cooldown_skips += 1
            elif refine_ctx is not None:
                fb, dreamer, mapper = (
                    refine_ctx["frame_buffer"],
                    refine_ctx["dreamer"],
                    refine_ctx["mapper"],
                )
                history_latents = dreamer.encode_history(fb.history())
                state_env = torch.from_numpy(np.asarray(obs["agent_pos"], dtype=np.float32))
                original_chunk = chunk_env.clone()
                r_now = (
                    dreamer.current_reward(fb.current())
                    if args.trigger in ("relative", "stagnation") else None
                )
                max_delta = args.max_delta_px / 256.0  # env px -> normalized units

                if args.condition == "refine":
                    chunk_env, stats = refine_gradient(
                        chunk_env, dreamer, mapper, history_latents, state_env,
                        knot_indices, theta=args.theta, K=args.K, lr=args.lr,
                        trigger=args.trigger, r_now=r_now, delta=args.delta,
                        max_delta=max_delta, accept_margin=args.accept_margin,
                    )
                else:  # best_of_n
                    chunk_env, stats = refine_best_of_n(
                        chunk_env, dreamer, mapper, history_latents, state_env,
                        knot_indices, theta=args.theta,
                        n_candidates=args.best_of_n, sigma=args.sigma,
                        trigger=args.trigger, r_now=r_now, delta=args.delta,
                        max_delta=max_delta, accept_margin=args.accept_margin,
                    )
                chunk_stats.append(stats.__dict__)
                if stats.accepted:
                    cooldown_left = args.cooldown_chunks

                if collect_viz and stats.triggered and len(viz_chunks) < 4:
                    viz_chunks.append({
                        "step": step,
                        "render": env.render(),
                        "original_chunk": original_chunk.cpu().numpy().tolist(),
                        "refined_chunk": chunk_env.cpu().numpy().tolist(),
                        "stats": stats.__dict__,
                    })

            executed = chunk_env[chunk_start : chunk_start + n_action_steps]
            action_queue = list(executed.cpu().numpy())

        action = action_queue.pop(0)
        obs, reward, terminated, truncated, info = env.step(action)
        if refine_ctx is not None:
            refine_ctx["frame_buffer"].push(obs["pixels"])

        coverage = float(info.get("coverage", reward * 0.95))
        coverages.append(coverage)
        max_coverage = max(max_coverage, coverage)
        success = success or bool(info.get("is_success", False))
        if terminated or truncated:
            break

    record = {
        "seed": seed,
        "success": success,
        "max_coverage": max_coverage,
        "n_steps": step + 1,
        "mean_chunk_gen_s": float(np.mean(base_latency)),
        "n_cooldown_skips": n_cooldown_skips,
        "chunk_stats": chunk_stats,
        "coverages": coverages,
    }
    if viz_chunks:
        record["viz_chunks"] = viz_chunks
    return record


def save_visualizations(record: dict, out_dir: Path, refine_ctx: dict | None, args) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    seed = record["seed"]

    # Coverage curve with refinement-trigger markers
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(record["coverages"], lw=1.5)
    if record["chunk_stats"]:
        n_act = 8
        for i, cs in enumerate(record["chunk_stats"]):
            if cs["triggered"] and cs["accepted"]:
                ax.axvline(i * n_act, color="tab:red", alpha=0.4, lw=0.8)
    ax.set_xlabel("env step")
    ax.set_ylabel("coverage")
    ax.set_title(f"seed {seed}  success={record['success']}  max_cov={record['max_coverage']:.3f}")
    fig.savefig(out_dir / f"coverage_seed{seed}.png", dpi=120, bbox_inches="tight")
    plt.close(fig)

    # Workspace overlays: original vs refined action polylines (scaled to render size)
    for j, viz in enumerate(record.get("viz_chunks", [])):
        render = np.asarray(viz["render"])
        scale = render.shape[0] / 512.0
        orig = np.asarray(viz["original_chunk"]) * scale
        ref = np.asarray(viz["refined_chunk"]) * scale
        fig, ax = plt.subplots(figsize=(5, 5))
        ax.imshow(render)
        ax.plot(orig[:, 0], orig[:, 1], "o-", color="tab:blue", ms=3, lw=1.5, label="original")
        ax.plot(ref[:, 0], ref[:, 1], "o-", color="tab:red", ms=3, lw=1.5, label="refined")
        s = viz["stats"]
        ax.set_title(f"step {viz['step']}  r: {s['r_before']:.3f} → {s['r_after']:.3f}"
                     f"  accepted={s['accepted']}")
        ax.legend()
        ax.axis("off")
        fig.savefig(out_dir / f"chunk_overlay_seed{seed}_{j}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def aggregate(records: list[dict], args) -> dict:
    n = len(records)
    successes = [r["success"] for r in records]
    k = sum(successes)
    p = k / n

    # Wilson 95% CI
    z = 1.96
    denom = 1 + z**2 / n
    center = (p + z**2 / (2 * n)) / denom
    half = z * np.sqrt(p * (1 - p) / n + z**2 / (4 * n**2)) / denom

    all_chunks = [cs for r in records for cs in r["chunk_stats"]]
    triggered = [cs for cs in all_chunks if cs["triggered"]]
    accepted = [cs for cs in triggered if cs["accepted"]]

    agg = {
        "condition": args.condition,
        "n_episodes": n,
        "success_rate": p,
        "success_ci95": [max(0.0, center - half), min(1.0, center + half)],
        "mean_max_coverage": float(np.mean([r["max_coverage"] for r in records])),
        "mean_steps": float(np.mean([r["n_steps"] for r in records])),
        "mean_chunk_gen_s": float(np.mean([r["mean_chunk_gen_s"] for r in records])),
    }
    if all_chunks:
        agg.update({
            "n_chunks": len(all_chunks),
            "trigger_fraction": len(triggered) / len(all_chunks),
            "accept_fraction": len(accepted) / max(1, len(triggered)),
            "mean_r_before": float(np.mean([cs["r_before"] for cs in triggered])) if triggered else None,
            "mean_r_after": float(np.mean([cs["r_after"] for cs in triggered])) if triggered else None,
            "refine_latency_mean_s": float(np.mean([cs["wall_clock_s"] for cs in all_chunks])),
            "refine_latency_p95_s": float(np.percentile([cs["wall_clock_s"] for cs in all_chunks], 95)),
        })
    return agg


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--condition", choices=["baseline", "refine", "best_of_n"], required=True)
    parser.add_argument("--num_episodes", type=int, default=300)
    parser.add_argument("--seed_base", type=int, default=1000)
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt")
    parser.add_argument("--policy_id", type=str, default="lerobot/diffusion_pusht")
    parser.add_argument("--embeddings_dir", type=str, default="embeddings/pusht_env_384_32")
    parser.add_argument("--trigger", choices=["absolute", "relative", "stagnation"],
                        default="stagnation",
                        help="absolute: dreamed reward < theta; relative: dreamed reward < "
                             "current + delta; stagnation: both (stuck below acceptable level)")
    parser.add_argument("--theta", type=float, default=0.8)
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--accept_margin", type=float, default=0.09,
                        help="execute refined chunk only if predicted improvement exceeds "
                             "this margin (384_32 reward-estimator holdout MAE is ~0.09)")
    parser.add_argument("--cooldown_chunks", type=int, default=4,
                        help="after an accepted refinement, skip refining this many chunks")
    parser.add_argument("--max_delta_px", type=float, default=15.0,
                        help="trust region: max knot deviation in env pixels")
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.02)
    parser.add_argument("--denoise_steps", type=int, default=5)
    parser.add_argument("--reward_frames", type=int, default=1)
    parser.add_argument("--best_of_n", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--horizon_skip", type=int, default=3)
    parser.add_argument("--num_knots", type=int, default=5)
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--save_viz_episodes", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    args = parser.parse_args()

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    (out_dir / "viz").mkdir(parents=True, exist_ok=True)

    policy, preprocessor, postprocessor = load_policy(args.policy_id, device)

    refine_ctx = None
    if args.condition != "baseline":
        predictor = load_predictor(args.checkpoint, device)
        reward = LatentReward(args.embeddings_dir, device)
        dreamer = Dreamer(
            predictor, reward,
            denoise_steps=args.denoise_steps,
            reward_frames=args.reward_frames,
        )
        refine_ctx = {
            "dreamer": dreamer,
            "mapper": build_mapper(device),
            "frame_buffer": FrameBuffer(HISTORY_OFFSETS, device),
        }

    env = gym.make(
        "gym_pusht/PushT-v0",
        obs_type="pixels_agent_pos",
        render_mode="rgb_array",
        max_episode_steps=args.max_steps,
    )

    records = []
    t_start = time.time()
    for i in range(args.num_episodes):
        seed = args.seed_base + i
        ep_path = out_dir / "episodes" / f"ep_{seed}.json"
        if ep_path.exists():
            # Resume: episodes are independently seeded, so completed ones can
            # be reloaded verbatim after an interrupted run
            with open(ep_path) as f:
                records.append(json.load(f))
            continue
        collect_viz = args.condition != "baseline" and i < args.save_viz_episodes
        record = run_episode(
            env, policy, preprocessor, postprocessor, seed, args, refine_ctx, collect_viz
        )
        if collect_viz or i < args.save_viz_episodes:
            save_visualizations(record, out_dir / "viz", refine_ctx, args)
        record.pop("viz_chunks", None)
        records.append(record)

        with open(ep_path, "w") as f:
            json.dump(record, f)
        elapsed = time.time() - t_start
        print(f"[{args.condition}] ep {i + 1}/{args.num_episodes} seed={seed} "
              f"success={record['success']} max_cov={record['max_coverage']:.3f} "
              f"({elapsed / (i + 1):.1f} s/ep)", flush=True)

    results = {
        "args": vars(args),
        "aggregate": aggregate(records, args),
        "episodes": [
            {k: r[k] for k in ("seed", "success", "max_coverage", "n_steps")} for r in records
        ],
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["aggregate"], indent=2))


if __name__ == "__main__":
    main()
