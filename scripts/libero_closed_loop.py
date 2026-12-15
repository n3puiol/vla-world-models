"""
Closed-loop evaluation of the planning-and-refinement loop on LIBERO with pi0.5.

The LIBERO counterpart of scripts/closed_loop_eval.py (PushT). The decision
logic is the same function, scripts/refinement.refine(), with the same
conditions and controls:

- baseline:         pi0.5 executed as is (n_action_steps actions per chunk)
- refine:           gradient refinement of the executed-window knots on the
                    dreamed reward (needs a differentiable reward, e.g. the
                    value head)
- best_of_n:        Gaussian knot perturbations, best by dreamed reward
- null_refine:      refine, never accepted (must match baseline on every seed)
- random_perturb:   random-sign knot deltas at the trust-region size
- resample:         on trigger, resample pi0.5 with fresh noise
- policy_best_of_n: N pi0.5 samples, best by dreamed reward
- oracle_best_of_n: the same candidates, best by the simulator (predicate
                    fraction after the executed window, 1 on success),
                    restored with LiberoBrancher

The world model dreams from the real history frames; video-conditioned
checkpoints also get the V-JEPA features of those frames, computed once per
decision (Dreamer.set_video_history). The value head is conditioned on the
task instruction (RewardContext.task).

Episodes: seed s runs task task_ids[i % n_tasks] from init state
init_state_offset + i // n_tasks, i = s - seed_base (envs/libero_harness.py
LiberoEpisodes). Convention (slurm/a100/README.md, section 8): tune on seeds
5000+ with init states 25..49 (shared with the harness, which uses 25..34),
then evaluate once on seeds 1000+ with init states 0..24, which no harness
anchor and no value-head training row comes from.

Output (output_dir): episodes/ep_<seed>.json and results.json, in the layout
scripts/analyze_closed_loop.py reads. `max_coverage` holds the best goal
predicate fraction reached (LIBERO's dense truth). `final_state_sha256`
fingerprints the final MuJoCo state: null_refine must reproduce baseline's on
every seed, otherwise the run is nondeterministic.

Usage:
    python scripts/libero_closed_loop.py --condition refine --reward value_head \\
        --value_head outputs/value_head/libero_v2/selected/model.pt \\
        --checkpoint checkpoints/predictor_libero_v2/checkpoint_best.pt \\
        --seed_base 5000 --init_state_offset 25 --num_episodes 250 \\
        --output_dir eval_output/closed_loop/libero_v2/tune/refine
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from envs.branching import Snapshot, stack_obs  # noqa: E402
from envs.libero_harness import (  # noqa: E402
    ACTION_HIGH,
    ACTION_LOW,
    SUITE_MAX_STEPS,
    LerobotVLABatchPolicy,
    LiberoEpisodes,
    LiberoSimBrancher,
    check_world_model_norm_stats,
)
from models.config import history_offsets as config_history_offsets  # noqa: E402
from reward.base import RewardContext  # noqa: E402
from scripts.closed_loop_eval import CONDITIONS, aggregate, args_hash, load_random_deltas  # noqa: E402
from scripts.refinement import Dreamer, FrameBuffer, RefineConfig, layout_from_config, refine  # noqa: E402


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--condition", choices=CONDITIONS, required=True)
    p.add_argument("--label", default=None, help="run label for analyze_closed_loop.py (default: dir name)")
    p.add_argument("--output_dir", required=True)
    p.add_argument("--num_episodes", type=int, default=250)
    p.add_argument("--seed_base", type=int, default=1000)
    p.add_argument("--suite", default="libero_10")
    p.add_argument("--task_ids", type=int, nargs="*", default=None, help="default: every task of the suite")
    p.add_argument("--init_state_offset", type=int, default=0)
    p.add_argument("--camera_size", type=int, default=256)
    p.add_argument("--control_mode", default="relative", choices=["relative", "absolute"])
    p.add_argument("--max_steps", type=int, default=None, help="default: the suite's horizon")
    p.add_argument("--policy_id", default="lerobot/pi05_libero_finetuned")
    p.add_argument("--n_action_steps", type=int, default=10, help="actions executed per pi0.5 chunk")
    p.add_argument("--checkpoint", default=None, help="LIBERO world model (all conditions but baseline)")
    p.add_argument("--weights", choices=["auto", "ema", "raw"], default="auto")
    p.add_argument("--reward", choices=["value_head"], default="value_head")
    p.add_argument("--value_head", default=None)
    p.add_argument("--value_head_k", type=float, default=None)
    p.add_argument("--trigger", choices=["absolute", "relative", "stagnation"], default="stagnation")
    p.add_argument("--theta", type=float, default=0.8)
    p.add_argument("--delta", type=float, default=0.0)
    p.add_argument("--accept_margin", type=float, default=0.0)
    p.add_argument("--cooldown_chunks", type=int, default=2)
    p.add_argument("--max_delta", type=float, default=0.06, help="trust region in model units")
    p.add_argument("--K", type=int, default=5)
    p.add_argument("--lr", type=float, default=0.02)
    p.add_argument("--denoise_steps", type=int, default=5)
    p.add_argument("--reward_frame", choices=["end_of_executed", "last", "mean_executed"],
                   default="end_of_executed")
    p.add_argument("--best_of_n", type=int, default=16)
    p.add_argument("--sigma", type=float, default=0.05)
    p.add_argument("--accept_noise_draws", type=int, default=4)
    p.add_argument("--accept_se_mult", type=float, default=2.0)
    p.add_argument("--r_now_source", choices=["dream0"], default="dream0")
    p.add_argument("--max_dream_gap", type=float, default=None)
    p.add_argument("--random_accept_prob", type=float, default=0.5)
    p.add_argument("--random_delta_file", default=None)
    p.add_argument("--grad_checkpointing", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--force_resume", action="store_true")
    p.add_argument("--device", default="cuda")
    return p


def build_refine_config(args) -> RefineConfig:
    return RefineConfig(
        theta=args.theta, trigger=args.trigger, delta=args.delta, max_delta=args.max_delta,
        accept_margin=args.accept_margin, env_low=ACTION_LOW, env_high=ACTION_HIGH,
        optimize_window="executed", optimizer="sgd_normalized", K=args.K, lr=args.lr,
        accept_noise_draws=args.accept_noise_draws, accept_se_mult=args.accept_se_mult,
        r_now_source=args.r_now_source, max_dream_gap=args.max_dream_gap,
        n_candidates=args.best_of_n, sigma=args.sigma, random_accept_prob=args.random_accept_prob,
        random_deltas=load_random_deltas(args.random_delta_file),
    )


class LoopParts:
    """What an episode needs; built once (see build_loop) or by hand in tests."""

    def __init__(self, brancher: LiberoSimBrancher, policy: LerobotVLABatchPolicy,
                 resampler: LerobotVLABatchPolicy, dreamer: Dreamer | None = None, mapper=None, layout=None,
                 frame_buffer: FrameBuffer | None = None, refine_cfg: RefineConfig | None = None):
        self.brancher, self.policy, self.resampler = brancher, policy, resampler
        self.dreamer, self.mapper, self.layout = dreamer, mapper, layout
        self.fb, self.refine_cfg = frame_buffer, refine_cfg


def oracle_score(brancher: LiberoSimBrancher, snap: Snapshot, chunk: np.ndarray, n_exec: int) -> float:
    """Simulator value of executing chunk[:n_exec] from snap: 1 on success,
    else the goal predicate fraction at the end of the window."""
    ro = brancher.rollout(snap, np.asarray(chunk, dtype=np.float64)[:n_exec])
    return 1.0 if ro.success else float(ro.dense[-1])


def run_episode(parts: LoopParts, seed: int, args, max_steps: int) -> dict:
    br, policy = parts.brancher, parts.policy
    refining = args.condition != "baseline"
    task_id, init_id = br.episodes.task_id(seed), br.episodes.init_state_id(seed)
    instruction = br.instruction(seed)
    torch.manual_seed(seed)
    np.random.seed(seed)
    live = br._new_env_for(task_id)  # outside the pool: branch rollouts never touch it
    try:
        obs = br._reset(live, seed)
        policy.reset(1, seed)
        parts.resampler.reset(1, seed + 1_000_003)  # control resamples: own noise stream
        if refining:
            parts.fb.reset(obs["pixels"])
            parts.dreamer.set_context(RewardContext(task=instruction))
        n_exec = policy.n_action_steps
        dev = parts.dreamer.device if refining else torch.device("cpu")

        queue: list[np.ndarray] = []
        executed: list[np.ndarray] = []
        dense: list[float] = []
        chunk_stats, latency = [], []
        success, cooldown, n_cooldown = False, 0, 0
        step = 0
        for step in range(max_steps):  # noqa: B007
            if not queue:
                t0 = time.perf_counter()
                policy.observe(stack_obs([obs]))
                chunk = policy.sample_chunks(1)[0, 0]  # [T, 7] env units
                latency.append(time.perf_counter() - t0)
                if refining and cooldown > 0:
                    cooldown -= 1
                    n_cooldown += 1
                elif refining:
                    fb, dreamer = parts.fb, parts.dreamer
                    hist, cur = fb.history_latents(), fb.current_latent()
                    dreamer.set_video_history(fb.history())  # no-op without video conditioning
                    here = Snapshot(seed=seed, prefix=np.asarray(executed).reshape(-1, 7), state=br._state(live),
                                    obs_history=[obs], dense=dense[-1] if dense else br._dense(live),
                                    task=instruction, extra=br._capture(live))
                    cur_obs = obs

                    def sample_policy_chunks(n, _obs=cur_obs):
                        parts.resampler.observe(stack_obs([_obs]))
                        return list(torch.as_tensor(parts.resampler.sample_chunks(n)[0], dtype=torch.float32,
                                                    device=dev))

                    def oracle_scores(chunks, _snap=here):
                        return [oracle_score(br, _snap, c.cpu().numpy(), n_exec) for c in chunks]

                    chunk_t, stats = refine(
                        args.condition, torch.as_tensor(chunk, dtype=torch.float32, device=dev), dreamer,
                        parts.mapper, hist, torch.as_tensor(obs["agent_pos"], dtype=torch.float32),
                        parts.layout, parts.refine_cfg, current_latent=cur,
                        sample_policy_chunks=sample_policy_chunks, oracle_scores=oracle_scores,
                    )
                    stats.env_step = step
                    chunk_stats.append(stats.__dict__)
                    if stats.accepted:
                        cooldown = args.cooldown_chunks
                    chunk = chunk_t.cpu().numpy().astype(np.float64)
                queue = list(chunk[:n_exec])
            a = np.asarray(queue.pop(0), dtype=np.float64)
            executed.append(a)
            obs, d, s = br._step(live, a, render=True)
            dense.append(d)
            if refining:
                parts.fb.push(obs["pixels"])
            if s:
                success = True
                break
        # bit-level fingerprint of where the episode ended: null_refine must equal baseline
        final_state = hashlib.sha256(np.ascontiguousarray(br._state(live)).tobytes()).hexdigest()[:16]
    finally:
        br._close_env(live)
    return {
        "seed": seed, "task_id": task_id, "init_state_id": init_id, "task": instruction,
        "success": success, "max_coverage": float(max(dense)) if dense else 0.0, "n_steps": step + 1,
        "mean_chunk_gen_s": float(np.mean(latency)) if latency else 0.0, "n_cooldown_skips": n_cooldown,
        "n_triggered": sum(1 for cs in chunk_stats if cs["triggered"]),
        "n_accepted": sum(1 for cs in chunk_stats if cs["accepted"]),
        "chunk_stats": chunk_stats, "coverages": dense, "final_state_sha256": final_state,
    }


def build_loop(args, device) -> tuple[LoopParts, object]:
    from envs.libero_harness import lerobot_libero_factory, load_vla_policy

    factory = lerobot_libero_factory(args.suite, camera_size=args.camera_size, control_mode=args.control_mode)
    task_ids = list(args.task_ids) if args.task_ids else list(range(factory.n_tasks))
    n_init = len(factory(task_ids[0])._init_states)
    episodes = LiberoEpisodes(args.suite, task_ids, args.seed_base, args.init_state_offset, n_init)
    brancher = LiberoSimBrancher(episodes, factory, max_pooled_envs=args.best_of_n + 2)
    pol, pre, post = load_vla_policy(args.policy_id, device)
    policy = LerobotVLABatchPolicy(pol, pre, post, device, n_action_steps=args.n_action_steps)
    resampler = LerobotVLABatchPolicy(pol, pre, post, device, n_action_steps=args.n_action_steps)
    parts = LoopParts(brancher, policy, resampler)
    predictor = None
    if args.condition != "baseline":
        from scripts.closed_loop_eval import build_mapper, load_predictor

        if not args.checkpoint:
            raise SystemExit(f"--condition {args.condition} needs --checkpoint (the LIBERO world model)")
        predictor = load_predictor(args.checkpoint, device,
                                   use_ema={"auto": None, "ema": True, "raw": False}[args.weights])
        try:
            check_world_model_norm_stats((getattr(predictor, "checkpoint_info", None) or {}).get("norm_stats"),
                                         args.checkpoint)
        except ValueError as e:
            raise SystemExit(str(e)) from None
        layout = layout_from_config(predictor.config, 1, args.n_action_steps, policy_horizon=policy.horizon)
        from reward.value_head import ValueHeadReward

        if not args.value_head:
            raise SystemExit("--reward value_head needs --value_head <checkpoint>")
        reward = ValueHeadReward.load(args.value_head, predictor=predictor, device=device, k=args.value_head_k)
        dreamer = Dreamer(predictor, reward, denoise_steps=args.denoise_steps,
                          use_grad_checkpointing=args.grad_checkpointing,
                          reward_frame_indices=layout.reward_frame_indices(args.reward_frame))
        offsets = config_history_offsets(predictor.config)
        parts.dreamer, parts.mapper, parts.layout = dreamer, build_mapper(device, predictor), layout
        parts.fb = FrameBuffer(offsets, device, encoder=predictor.encode_history, preprocess_on_device=True)
        parts.refine_cfg = build_refine_config(args)
        print(f"[layout] knots={layout.knot_indices} executed={layout.executed_slice()} "
              f"reward_frames={dreamer.reward_frame_indices} history_offsets={offsets} "
              f"video={dreamer.uses_video}")
    return parts, predictor


def main() -> None:
    from models.provenance import provenance

    args = build_parser().parse_args()
    args.label = args.label or Path(args.output_dir).name
    max_steps = args.max_steps or SUITE_MAX_STEPS[args.suite]
    device = torch.device(args.device)
    out_dir = Path(args.output_dir)
    (out_dir / "episodes").mkdir(parents=True, exist_ok=True)
    run_hash = args_hash(args)
    parts, predictor = build_loop(args, device)

    records = []
    t_start = time.time()
    for i in range(args.num_episodes):
        seed = args.seed_base + i
        ep_path = out_dir / "episodes" / f"ep_{seed}.json"
        if ep_path.exists():
            rec = json.loads(ep_path.read_text())
            if rec.get("args_hash") != run_hash and not args.force_resume:
                raise SystemExit(f"{ep_path} was written with different arguments; use a new --output_dir "
                                 "or --force_resume")
            records.append(rec)
            continue
        rec = run_episode(parts, seed, args, max_steps)
        rec["args_hash"] = run_hash
        ep_path.write_text(json.dumps(rec))
        records.append(rec)
        print(f"[{args.condition}] ep {i + 1}/{args.num_episodes} seed={seed} task={rec['task_id']} "
              f"init={rec['init_state_id']} success={rec['success']} steps={rec['n_steps']} "
              f"accepted={rec['n_accepted']} ({(time.time() - t_start) / (i + 1):.1f} s/ep)", flush=True)

    per_task: dict[int, list[bool]] = {}
    for r in records:
        per_task.setdefault(int(r["task_id"]), []).append(bool(r["success"]))
    results = {
        "args": vars(args), "args_hash": run_hash,
        "provenance": provenance(model=predictor, extra={"policy_id": args.policy_id, "env": "libero",
                                                         "suite": args.suite}),
        "aggregate": {**aggregate(records, args),
                      "success_rate_per_task": {k: float(np.mean(v)) for k, v in sorted(per_task.items())}},
        "episodes": [{k: r.get(k) for k in ("seed", "task_id", "init_state_id", "success", "max_coverage",
                                            "n_steps", "n_triggered", "n_accepted")} for r in records],
    }
    (out_dir / "results.json").write_text(json.dumps(results, indent=2, default=str))
    print(json.dumps(results["aggregate"], indent=2, default=str))


if __name__ == "__main__":
    main()
