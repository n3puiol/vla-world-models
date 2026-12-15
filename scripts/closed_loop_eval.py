"""
Closed-loop evaluation of the planning-and-refinement loop (Algorithm 1) on PushT.

Conditions:
- baseline:         pretrained lerobot/diffusion_pusht Diffusion Policy, executed as-is
- refine:           before executing each action chunk, dream the future with the
                    world model, estimate reward, and if triggered take K gradient
                    ascent steps on the action knots (Algorithm 1)
- best_of_n:        sampling ablation: perturb the chunk N times, dream all in one
                    batch, execute the highest-reward candidate
Controls (all share the trigger and cooldown logic of `refine`):
- null_refine:      refine, but never accept (must match baseline on every seed;
                    any discordant pair reveals nondeterminism)
- random_perturb:   random-sign knot deltas at the trust-region size (or magnitudes
                    drawn from --random_delta_file), accepted with probability
                    --random_accept_prob
- resample:         on trigger, resample the policy with fresh noise
- policy_best_of_n: N policy samples, picked by dreamed reward
- oracle_best_of_n: the same candidates, picked by true coverage from a replayed env

Episodes are seeded seed_base + i so all conditions share initial states for
paired comparison (exact McNemar in scripts/analyze_closed_loop.py).

Seed convention (review 2.3): tune on seeds 5000-5199 (--seed_base 5000
--num_episodes 200), freeze every hyperparameter and the checkpoint, then run
the final evaluation once on seeds 1000-1299 (--seed_base 1000). Calibration
uses 9300+, gates 9100+ and 9200.

--legacy_refinement reproduces the pre-review loop (all knots optimized, last
dreamed frame scored, Adam with the last iterate, in-sample acceptance,
real-frame r_now, raw weights) so older runs stay explainable.

Usage:
    python scripts/closed_loop_eval.py --condition refine --num_episodes 300 \\
        --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt \\
        --embeddings_dir embeddings/pusht_env_384_32 \\
        --output_dir eval_output/closed_loop/refine
"""

import argparse
import hashlib
import json
import logging
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from data.utils import NormStat  # noqa: E402
from models import Predictor  # noqa: E402
from models.checkpoint import load_predictor as _load_predictor  # noqa: E402
from models.config import history_offsets as config_history_offsets  # noqa: E402
from models.provenance import provenance  # noqa: E402
from scripts.refinement import (  # noqa: E402
    ActionSpaceMapper,
    Dreamer,
    FrameBuffer,
    KnotLayout,
    RefineConfig,
    layout_from_config,
    refine,
)

logger = logging.getLogger(__name__)

# The pretrained lerobot/diffusion_pusht checkpoint normalized images with
# ImageNet statistics (stored as normalize_inputs buffers in its safetensors),
# not with the lerobot/pusht dataset image stats. Only used by the fallback
# processor reconstruction in load_policy.
_IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32).reshape(3, 1, 1)
_IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32).reshape(3, 1, 1)

WM_DATASET = "n3puiol/pusht_synthetic_10k_lerobotv3"
# Legacy history layout; the closed loop reads the layout from the checkpoint
LEGACY_HISTORY_OFFSETS = (-15, -12, -9, -6, -3)

CONDITIONS = [
    "baseline", "refine", "best_of_n",
    "null_refine", "random_perturb", "resample", "policy_best_of_n", "oracle_best_of_n",
]
# Arguments that do not change what an episode computes (excluded from the resume hash)
_NON_SEMANTIC_ARGS = {"num_episodes", "output_dir", "save_viz_episodes", "force_resume", "label"}


def load_predictor(checkpoint_path: str, device: torch.device, use_ema: bool | None = None) -> Predictor:
    """Shared loader (models/checkpoint.py). use_ema=None: EMA if present."""
    return _load_predictor(checkpoint_path, device, use_ema=use_ema)


def load_policy(policy_id: str, device: torch.device, allow_fallback: bool = True):
    """Load the diffusion policy and the processors saved with it.

    Falls back to rebuilding the processors from the current lerobot/pusht hub
    stats (with the ImageNet image override) only when the saved processors
    cannot be loaded. Returns (policy, preprocessor, postprocessor) and sets
    policy.processor_source to "pretrained" or "reconstructed".
    """
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    policy = DiffusionPolicy.from_pretrained(policy_id)
    policy.eval().to(device)
    overrides = {"device_processor": {"device": str(device)}}
    try:
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config, pretrained_path=policy_id, preprocessor_overrides=overrides,
        )
        policy.processor_source = "pretrained"
    except Exception as e:  # noqa: BLE001 - hub layout differs between policy releases
        if not allow_fallback:
            raise
        logger.warning(
            "Could not load the processors saved with %s (%s: %s); rebuilding them from "
            "lerobot/pusht stats with the ImageNet image override", policy_id, type(e).__name__, e,
        )
        print(f"[policy] WARNING: saved processors unavailable ({type(e).__name__}); using fallback")
        from lerobot.datasets import LeRobotDatasetMetadata

        stats = LeRobotDatasetMetadata("lerobot/pusht").stats
        stats["observation.image"]["mean"] = _IMAGENET_MEAN
        stats["observation.image"]["std"] = _IMAGENET_STD
        preprocessor, postprocessor = make_pre_post_processors(
            policy.config, dataset_stats=stats, preprocessor_overrides=overrides,
        )
        policy.processor_source = "reconstructed"
    print(f"[policy] {policy_id} processors={policy.processor_source}")
    return policy, preprocessor, postprocessor


def check_calibration(embeddings_dir: str | Path, predictor: Predictor, allow_mismatch: bool = False) -> None:
    """Reward anchors are only valid for the exact encoder weights they were
    computed with (review 1.13). New calibration.json files store provenance;
    compare its state-dict hash with the loaded model. Older files have none:
    they were computed by the pre-review loader, i.e. with raw weights."""
    calib_path = Path(embeddings_dir) / "calibration.json"
    calib = json.loads(calib_path.read_text())
    info = predictor.checkpoint_info
    prov = (calib.get("provenance") or {}).get("checkpoint") or {}
    if prov.get("state_dict_sha256"):
        if prov["state_dict_sha256"] == info["state_dict_sha256"]:
            return
        msg = (f"{calib_path} was computed with different weights ({prov.get('path')}, "
               f"weights={prov.get('weights')}) than the loaded model ({info['path']}, "
               f"weights={info['weights']}). Recalibrate or pass the matching --weights.")
    elif info["weights"] == "raw":
        print(f"[calibration] {calib_path} has no provenance; assuming it was computed with "
              f"raw weights of this checkpoint (cannot verify)")
        return
    else:
        msg = (f"{calib_path} has no provenance, so it was written by the pre-review script with "
               f"raw weights, but the model was loaded with EMA weights (the CNN encoder differs). "
               f"Recalibrate with scripts/recalibrate_reward_env.py, or pass --weights raw.")
    if allow_mismatch:
        print(f"[calibration] WARNING: {msg}")
    else:
        raise SystemExit(msg)


def _to_norm_stat(s) -> NormStat:
    return NormStat(
        mean=np.asarray(s["mean"], dtype=np.float64).flatten(),
        std=np.asarray(s["std"], dtype=np.float64).flatten(),
        min=np.asarray(s["min"], dtype=np.float64).flatten(),
        max=np.asarray(s["max"], dtype=np.float64).flatten(),
    )


def build_mapper(device: torch.device, predictor: Predictor | None = None) -> ActionSpaceMapper:
    """Mapper from the normalization stats stored in the checkpoint (new
    checkpoints, review 1.7), falling back to the WM_DATASET hub stats."""
    info = getattr(predictor, "checkpoint_info", None) or {}
    ns = info.get("norm_stats")
    if ns and ns.get("action") and ns.get("state"):
        print("[mapper] normalization stats from checkpoint")
        return ActionSpaceMapper(_to_norm_stat(ns["action"]), _to_norm_stat(ns["state"]), device)

    from lerobot.datasets import LeRobotDatasetMetadata

    stats = LeRobotDatasetMetadata(WM_DATASET).stats
    print(f"[mapper] normalization stats from {WM_DATASET} (legacy checkpoint)")
    return ActionSpaceMapper(
        action_stat=_to_norm_stat(stats["action"]),
        state_stat=_to_norm_stat(stats["observation.state"]),
        device=device,
    )


def generate_chunks(policy, postprocessor, generator: torch.Generator, n: int = 1) -> torch.Tensor:
    """Sample n full `horizon`-length action sequences in env units: [n, T, A].

    Mirrors DiffusionPolicy.predict_action_chunk / generate_actions but skips
    the [start:start+n_action_steps] slice so the refinement loop sees the
    whole horizon (the world-model knots extend past the executed window).
    """
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

    stacked = {
        k: torch.stack(list(policy._queues[k]), dim=1)
        for k in (OBS_STATE, OBS_IMAGES)
        if k in policy._queues
    }
    with torch.no_grad():
        global_cond = policy.diffusion._prepare_global_conditioning(stacked)
        if n > 1:
            global_cond = global_cond.expand(n, -1)
        seq_norm = policy.diffusion.conditional_sample(
            n, global_cond=global_cond, generator=generator
        )  # [n, T, A]
    t, a = seq_norm.shape[1], seq_norm.shape[2]
    seq_env = postprocessor(seq_norm.reshape(n * t, a))  # unnormalize, rows as batch dim
    return seq_env.float().reshape(n, t, a)


def generate_full_chunk(policy, postprocessor, generator: torch.Generator) -> torch.Tensor:
    """One full chunk [T, A] in env units.

    The dedicated generator keeps the policy's diffusion noise stream
    identical across conditions: refinement draws (dream noise, candidate
    perturbations) consume the global RNG, which would otherwise desync the
    policy's noise from the baseline run even when no refinement is accepted.
    """
    from lerobot.utils.constants import OBS_IMAGES, OBS_STATE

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


def make_env(max_steps: int = 300, obs_type: str = "pixels_agent_pos"):
    import gym_pusht  # noqa: F401
    import gymnasium as gym

    return gym.make(
        "gym_pusht/PushT-v0",
        obs_type=obs_type,
        render_mode="rgb_array",
        max_episode_steps=max_steps,
    )


def env_state(env) -> np.ndarray:
    """Physical state of a gym-pusht env: agent pos/vel, block pos/vel/angle/angular vel."""
    u = env.unwrapped
    return np.array([
        *u.agent.position, *u.agent.velocity,
        *u.block.position, *u.block.velocity, u.block.angle, u.block.angular_velocity,
    ], dtype=np.float64)


class EnvReplayer:
    """Branch a PushT episode by replaying reset(seed) plus the executed prefix.

    gym-pusht exposes `_set_state` (via reset(options={"reset_to_state": ...})),
    but it only sets positions and steps the space once, so velocities and
    contact state are not restored. Replay is exact because step() uses no RNG;
    every branch asserts that the replayed state equals the live state.
    The replay env uses obs_type="state" so it never renders.
    """

    def __init__(self, max_steps: int = 10_000):
        self.env = make_env(max_steps=max_steps, obs_type="state")

    def branch(self, seed: int, prefix: list[np.ndarray], live_state: np.ndarray | None,
               actions: np.ndarray) -> float:
        self.env.reset(seed=seed)
        for a in prefix:
            self.env.step(a)
        if live_state is not None:
            replayed = env_state(self.env)
            if not np.allclose(replayed, live_state, rtol=0.0, atol=1e-9):
                raise AssertionError(
                    f"replay is not deterministic: max |diff| = {np.abs(replayed - live_state).max():.3e}"
                )
        coverage = 0.0
        for a in actions:
            _, reward, term, trunc, info = self.env.step(a)
            coverage = float(info.get("coverage", reward * 0.95))
            if term or trunc:
                break
        return coverage


def args_hash(args) -> str:
    d = {k: v for k, v in sorted(vars(args).items()) if k not in _NON_SEMANTIC_ARGS}
    if d.get("reward", "global_latent") == "global_latent":
        # Runs from before --reward existed keep their hash (and stay resumable)
        for k in ("reward", "value_head", "value_head_k"):
            d.pop(k, None)
    return hashlib.sha256(json.dumps(d, sort_keys=True, default=str).encode()).hexdigest()[:16]


def load_random_deltas(path: str | None) -> list | None:
    """Knot deltas for random_perturb: a JSON list of [num_knots][action_dim]
    arrays, or a closed-loop output dir whose episodes/*.json contain accepted
    refinements with logged `knot_deltas`."""
    if not path:
        return None
    p = Path(path)
    if p.is_dir():
        deltas = []
        for f in sorted((p / "episodes").glob("ep_*.json")):
            rec = json.loads(f.read_text())
            deltas += [cs["knot_deltas"] for cs in rec.get("chunk_stats", [])
                       if cs.get("accepted") and cs.get("knot_deltas") is not None]
    else:
        deltas = json.loads(p.read_text())
    if not deltas:
        raise ValueError(f"no knot deltas found in {path}")
    print(f"[random_perturb] {len(deltas)} logged knot deltas from {path}")
    return deltas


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
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.utils import populate_queues
    from lerobot.utils.constants import OBS_IMAGES

    torch.manual_seed(seed)
    np.random.seed(seed)
    policy_generator = torch.Generator(device=args.device)
    policy_generator.manual_seed(seed)
    # Separate stream for control-condition resamples, so the main policy
    # stream stays aligned with the baseline run
    resample_generator = torch.Generator(device=args.device)
    resample_generator.manual_seed(seed + 1_000_003)
    obs, _ = env.reset(seed=seed)
    policy.reset()

    if refine_ctx is not None:
        refine_ctx["frame_buffer"].reset(obs["pixels"])

    n_action_steps = policy.config.n_action_steps
    layout: KnotLayout | None = refine_ctx["layout"] if refine_ctx is not None else None
    chunk_start = policy.config.n_obs_steps - 1

    action_queue: list[np.ndarray] = []
    executed_actions: list[np.ndarray] = []
    success = False
    max_coverage = 0.0
    coverages = []
    chunk_stats = []
    viz_chunks = []
    base_latency = []
    cooldown_left = 0
    n_cooldown_skips = 0
    replayer = refine_ctx.get("replayer") if refine_ctx is not None else None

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
            # chunks to execute before intervening again; repeated back-to-back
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
                cfg: RefineConfig = refine_ctx["refine_cfg"]
                if fb.encoder is not None:
                    history_latents = fb.history_latents()
                    current_latent = fb.current_latent()
                else:
                    history_latents = dreamer.encode_history(fb.history())
                    current_latent = dreamer.current_latent(fb.current())
                # Video-conditioned world models (LIBERO): V-JEPA features of the
                # same real history frames, once per decision (no-op otherwise)
                if dreamer.uses_video:
                    dreamer.set_video_history(fb.history())
                state_env = torch.from_numpy(np.asarray(obs["agent_pos"], dtype=np.float32))
                original_chunk = chunk_env.clone()
                r_now_real = None
                if cfg.r_now_source == "real" and cfg.trigger in ("relative", "stagnation"):
                    r_now_real = dreamer.current_reward(fb.current())

                live = env_state(env) if replayer is not None else None
                prefix = list(executed_actions)

                def oracle_scores(chunks, _prefix=prefix, _live=live):
                    sl = layout.executed_slice()
                    return [replayer.branch(seed, _prefix, _live, c[sl].cpu().numpy()) for c in chunks]

                def sample_policy_chunks(n):
                    return list(generate_chunks(policy, postprocessor, resample_generator, n).to(args.device))

                chunk_env, stats = refine(
                    args.condition, chunk_env, dreamer, mapper, history_latents, state_env,
                    layout, cfg, r_now_real=r_now_real, current_latent=current_latent,
                    sample_policy_chunks=sample_policy_chunks,
                    oracle_scores=oracle_scores if replayer is not None else None,
                )
                stats.env_step = step
                if stats.accepted and args.log_realized and replayer is not None:
                    sl = layout.executed_slice()
                    cov_o = replayer.branch(seed, prefix, live, original_chunk[sl].cpu().numpy())
                    cov_r = replayer.branch(seed, prefix, live, chunk_env[sl].cpu().numpy())
                    realized = dict(stats.realized or {})
                    realized.update({
                        "coverage_original": cov_o, "coverage_refined": cov_r,
                        "realized_gain": cov_r - cov_o,
                        "predicted_gain": stats.r_after - (
                            stats.r_before_fresh if stats.r_before_fresh is not None else stats.r_before
                        ),
                    })
                    stats.realized = realized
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
        executed_actions.append(np.asarray(action))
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
        "n_triggered": sum(1 for cs in chunk_stats if cs["triggered"]),
        "n_accepted": sum(1 for cs in chunk_stats if cs["accepted"]),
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

    # Coverage curve with refinement-acceptance markers at the stored env step
    fig, ax = plt.subplots(figsize=(8, 3))
    ax.plot(record["coverages"], lw=1.5)
    for cs in record["chunk_stats"]:
        if cs["triggered"] and cs["accepted"] and cs.get("env_step") is not None:
            ax.axvline(cs["env_step"], color="tab:red", alpha=0.4, lw=0.8)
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
        ax.set_title(f"step {viz['step']}  r: {s['r_before']:.3f} -> {s['r_after']:.3f}"
                     f"  accepted={s['accepted']}")
        ax.legend()
        ax.axis("off")
        fig.savefig(out_dir / f"chunk_overlay_seed{seed}_{j}.png", dpi=120, bbox_inches="tight")
        plt.close(fig)


def _mean(xs):
    xs = [x for x in xs if x is not None]
    return float(np.mean(xs)) if xs else None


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
        "label": getattr(args, "label", None),
        "n_episodes": n,
        "success_rate": p,
        "success_ci95": [max(0.0, center - half), min(1.0, center + half)],
        "mean_max_coverage": float(np.mean([r["max_coverage"] for r in records])),
        "mean_steps": float(np.mean([r["n_steps"] for r in records])),
        "mean_chunk_gen_s": float(np.mean([r["mean_chunk_gen_s"] for r in records])),
    }
    if all_chunks:
        eps_acc = [r for r in records if any(cs["accepted"] for cs in r["chunk_stats"])]
        realized = [cs["realized"] for cs in accepted if cs.get("realized")]
        agg.update({
            "n_chunks": len(all_chunks),
            "trigger_fraction": len(triggered) / len(all_chunks),
            "accept_fraction": len(accepted) / max(1, len(triggered)),
            "n_vetoed": sum(1 for cs in all_chunks if cs.get("vetoed")),
            # r_after is the fresh-noise estimate when --accept_noise_draws > 0;
            # the in-sample value (biased upward) is reported separately
            "mean_r_before": _mean([cs["r_before"] for cs in triggered]),
            "mean_r_after": _mean([cs["r_after"] for cs in triggered]),
            "mean_r_after_insample": _mean([cs.get("r_after_insample") for cs in triggered]),
            "mean_r_before_fresh": _mean([cs.get("r_before_fresh") for cs in triggered]),
            "mean_exec_delta_norm_accepted": _mean([cs.get("exec_delta_norm") for cs in accepted]),
            "mean_nonexec_delta_norm_accepted": _mean([cs.get("nonexec_delta_norm") for cs in accepted]),
            "mean_dream_gap_rms": _mean([cs.get("dream_gap_rms") for cs in all_chunks]),
            "n_episodes_with_accept": len(eps_acc),
            "success_given_accept": (
                float(np.mean([r["success"] for r in eps_acc])) if eps_acc else None
            ),
            "refine_latency_mean_s": float(np.mean([cs["wall_clock_s"] for cs in all_chunks])),
            "refine_latency_p95_s": float(np.percentile([cs["wall_clock_s"] for cs in all_chunks], 95)),
        })
        if realized:
            rg = [x["realized_gain"] for x in realized if "realized_gain" in x]
            pg = [x["predicted_gain"] for x in realized if "predicted_gain" in x]
            agg["realized"] = {
                "n": len(rg),
                "mean_realized_gain": _mean(rg),
                "mean_predicted_gain": _mean(pg),
                "corr_predicted_realized": (
                    float(np.corrcoef(pg, rg)[0, 1]) if len(rg) > 2 and np.std(rg) > 0 and np.std(pg) > 0
                    else None
                ),
            }
    return agg


def resolve_args(args) -> argparse.Namespace:
    """Fill flags left at None with the corrected (or, with --legacy_refinement, legacy) value."""
    legacy = args.legacy_refinement
    defaults = {
        # name: (corrected default, legacy value)
        "optimize_window": ("executed", "all"),
        "reward_frame": ("end_of_executed", "last"),
        "optimizer": ("sgd_normalized", "adam"),
        "accept_noise_draws": (4, 0),
        "r_now_source": ("dream0", "real"),
        "weights": ("auto", "raw"),
        "latent_cache": (True, False),
    }
    for name, (new, old) in defaults.items():
        if getattr(args, name) is None:
            setattr(args, name, old if legacy else new)
    return args


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", choices=CONDITIONS, required=True)
    parser.add_argument("--label", type=str, default=None,
                        help="run label used by analyze_closed_loop.py (default: output dir name)")
    parser.add_argument("--num_episodes", type=int, default=300)
    parser.add_argument("--seed_base", type=int, default=1000,
                        help="episode i uses seed seed_base + i. Convention: 5000+ for tuning, "
                             "1000-1299 for the single final evaluation")
    parser.add_argument("--checkpoint", type=str,
                        default="checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt")
    parser.add_argument("--weights", choices=["auto", "ema", "raw"], default=None,
                        help="world-model weights: auto = EMA if the checkpoint has it "
                             "(default; legacy: raw)")
    parser.add_argument("--policy_id", type=str, default="lerobot/diffusion_pusht")
    parser.add_argument("--embeddings_dir", type=str, default="embeddings/pusht_env_384_32")
    parser.add_argument("--reward", choices=["global_latent", "value_head"], default="global_latent",
                        help="global_latent: calibrated goal-embedding reward (--embeddings_dir); "
                             "value_head: trained LatentValueHead ensemble (--value_head)")
    parser.add_argument("--value_head", type=str, default=None,
                        help="value-head checkpoint for --reward value_head")
    parser.add_argument("--value_head_k", type=float, default=None,
                        help="ensemble pessimism k (default: the checkpoint's value)")
    parser.add_argument("--trigger", choices=["absolute", "relative", "stagnation"],
                        default="stagnation",
                        help="absolute: dreamed reward < theta; relative: dreamed reward < "
                             "current + delta; stagnation: both (stuck below acceptable level)")
    parser.add_argument("--theta", type=float, default=0.8)
    parser.add_argument("--delta", type=float, default=0.0)
    parser.add_argument("--accept_margin", type=float, default=0.09,
                        help="execute the proposal only if its predicted improvement exceeds "
                             "this margin (384_32 reward-estimator holdout MAE is ~0.09)")
    parser.add_argument("--cooldown_chunks", type=int, default=4,
                        help="after an accepted refinement, skip refining this many chunks")
    parser.add_argument("--max_delta_px", type=float, default=15.0,
                        help="trust region: max knot deviation in env pixels")
    parser.add_argument("--K", type=int, default=5)
    parser.add_argument("--lr", type=float, default=0.02,
                        help="adam: learning rate; sgd_normalized: L2 step length per iteration "
                             "(model units, over the optimized knots)")
    parser.add_argument("--denoise_steps", type=int, default=5)
    parser.add_argument("--reward_frames", type=int, default=1,
                        help="number of last dreamed frames scored when --reward_frame last")
    parser.add_argument("--best_of_n", type=int, default=16)
    parser.add_argument("--sigma", type=float, default=0.05)
    parser.add_argument("--max_steps", type=int, default=300)
    parser.add_argument("--horizon_skip", type=int, default=None,
                        help="deprecated: read from the checkpoint; if given it must match")
    parser.add_argument("--num_knots", type=int, default=None,
                        help="deprecated: read from the checkpoint; if given it must match")
    # Review fixes (None = corrected default, or the legacy value with --legacy_refinement)
    parser.add_argument("--legacy_refinement", action="store_true",
                        help="reproduce the pre-review refinement loop")
    parser.add_argument("--optimize_window", choices=["executed", "all"], default=None,
                        help="knots optimized: inside the executed window (default) or all")
    parser.add_argument("--reward_frame", choices=["end_of_executed", "last", "mean_executed"],
                        default=None, help="dreamed frame(s) scored (default end_of_executed)")
    parser.add_argument("--optimizer", choices=["sgd_normalized", "adam"], default=None,
                        help="step rule (default sgd_normalized with best-iterate selection)")
    parser.add_argument("--accept_noise_draws", type=int, default=None,
                        help="fresh noise draws for acceptance (default 4; 0 = in-sample)")
    parser.add_argument("--accept_se_mult", type=float, default=2.0,
                        help="accept only if the mean fresh-noise gain exceeds this many standard errors")
    parser.add_argument("--r_now_source", choices=["dream0", "real"], default=None,
                        help="current-state reward for the trigger (default: dream frame 0)")
    parser.add_argument("--max_dream_gap", type=float, default=None,
                        help="veto refinement when the RMS latent gap between dream frame 0 and "
                             "the real current frame exceeds this")
    parser.add_argument("--latent_cache", action=argparse.BooleanOptionalAction, default=None,
                        help="encode each frame once into a latent ring buffer (default on)")
    parser.add_argument("--grad_checkpointing", action=argparse.BooleanOptionalAction, default=True,
                        help="activation checkpointing in the differentiable dream; at batch 1 "
                             "memory is rarely binding and --no-grad_checkpointing is faster")
    parser.add_argument("--compile_dream", action="store_true",
                        help="torch.compile the DiT used by the dream (optional, experimental)")
    # Controls
    parser.add_argument("--random_accept_prob", type=float, default=0.5,
                        help="random_perturb: acceptance probability (set to the refine run's "
                             "accept_fraction)")
    parser.add_argument("--random_delta_file", type=str, default=None,
                        help="random_perturb: JSON list of knot deltas, or a refine output dir")
    parser.add_argument("--log_realized", action="store_true",
                        help="for accepted proposals, replay the env to log realized vs predicted gain")
    parser.add_argument("--allow_calibration_mismatch", action="store_true",
                        help="warn instead of failing when the reward calibration was computed "
                             "with different world-model weights")
    parser.add_argument("--force_resume", action="store_true",
                        help="reuse episode files written with different arguments")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--save_viz_episodes", type=int, default=5)
    parser.add_argument("--device", type=str, default="cuda")
    return parser


def build_refine_config(args) -> RefineConfig:
    return RefineConfig(
        theta=args.theta, trigger=args.trigger, delta=args.delta,
        max_delta=args.max_delta_px / 256.0,  # env px -> normalized units
        accept_margin=args.accept_margin,
        optimize_window=args.optimize_window, optimizer=args.optimizer,
        K=args.K, lr=args.lr,
        accept_noise_draws=args.accept_noise_draws, accept_se_mult=args.accept_se_mult,
        r_now_source=args.r_now_source, max_dream_gap=args.max_dream_gap,
        n_candidates=args.best_of_n, sigma=args.sigma,
        random_accept_prob=args.random_accept_prob,
        random_deltas=load_random_deltas(args.random_delta_file),
    )


def main():
    args = resolve_args(build_parser().parse_args())
    if args.label is None:
        args.label = Path(args.output_dir).name

    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    (out_dir / "viz").mkdir(parents=True, exist_ok=True)
    run_hash = args_hash(args)

    policy, preprocessor, postprocessor = load_policy(args.policy_id, device)

    refine_ctx = None
    predictor = None
    if args.condition != "baseline":
        from reward.latent_reward import LatentReward

        use_ema = {"auto": None, "ema": True, "raw": False}[args.weights]
        predictor = load_predictor(args.checkpoint, device, use_ema=use_ema)
        layout = layout_from_config(
            predictor.config, policy.config.n_obs_steps, policy.config.n_action_steps,
            policy_horizon=policy.config.horizon,
            num_knots=args.num_knots, horizon_skip=args.horizon_skip,
        )
        if args.reward == "value_head":
            from reward.value_head import ValueHeadReward

            if not args.value_head:
                raise SystemExit("--reward value_head needs --value_head <checkpoint>")
            # load() refuses a head trained on another world model or other weights (EMA/raw)
            reward = ValueHeadReward.load(args.value_head, predictor=predictor, device=device,
                                          k=args.value_head_k)
        else:
            check_calibration(args.embeddings_dir, predictor, args.allow_calibration_mismatch)
            reward = LatentReward(args.embeddings_dir, device)
        if args.compile_dream:
            predictor._diffusion_transformer = torch.compile(predictor._diffusion_transformer, dynamic=False)
        dreamer = Dreamer(
            predictor, reward,
            denoise_steps=args.denoise_steps,
            use_grad_checkpointing=args.grad_checkpointing,
            reward_frame_indices=layout.reward_frame_indices(args.reward_frame, args.reward_frames),
        )
        offsets = config_history_offsets(predictor.config)
        print(f"[layout] knots={layout.knot_indices} executed={layout.executed_slice()} "
              f"optimized={layout.window_mask(args.optimize_window).tolist()} "
              f"reward_frames={dreamer.reward_frame_indices} history_offsets={offsets}")
        needs_replay = args.condition == "oracle_best_of_n" or args.log_realized
        refine_ctx = {
            "dreamer": dreamer,
            "mapper": build_mapper(device, predictor),
            "frame_buffer": FrameBuffer(
                offsets, device,
                encoder=predictor.encode_history if args.latent_cache else None,
                preprocess_on_device=not args.legacy_refinement,
            ),
            "layout": layout,
            "refine_cfg": build_refine_config(args),
            "replayer": EnvReplayer() if needs_replay else None,
        }

    env = make_env(max_steps=args.max_steps)

    records = []
    t_start = time.time()
    for i in range(args.num_episodes):
        seed = args.seed_base + i
        ep_path = out_dir / "episodes" / f"ep_{seed}.json"
        if ep_path.exists():
            # Resume: episodes are independently seeded, so completed ones can
            # be reloaded verbatim after an interrupted run, provided they were
            # produced with the same arguments
            with open(ep_path) as f:
                rec = json.load(f)
            if rec.get("args_hash") != run_hash and not args.force_resume:
                raise SystemExit(
                    f"{ep_path} was written with different arguments (args_hash "
                    f"{rec.get('args_hash')} != {run_hash}). Use a new --output_dir, or "
                    f"--force_resume to reuse it."
                )
            records.append(rec)
            continue
        collect_viz = args.condition != "baseline" and i < args.save_viz_episodes
        record = run_episode(
            env, policy, preprocessor, postprocessor, seed, args, refine_ctx, collect_viz
        )
        record["args_hash"] = run_hash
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
        "args_hash": run_hash,
        "provenance": provenance(
            model=predictor, checkpoint_path=args.checkpoint if predictor is None else None,
            embeddings_dir=args.embeddings_dir if predictor is not None else None,
            extra={"policy_id": args.policy_id,
                   "policy_processors": getattr(policy, "processor_source", None)},
        ),
        "aggregate": aggregate(records, args),
        "episodes": [
            {k: r.get(k) for k in ("seed", "success", "max_coverage", "n_steps", "n_triggered", "n_accepted")}
            for r in records
        ],
    }
    with open(out_dir / "results.json", "w") as f:
        json.dump(results, f, indent=2)
    print(json.dumps(results["aggregate"], indent=2))


if __name__ == "__main__":
    main()
