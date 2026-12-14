"""
Verification gates for the closed-loop refinement experiment (run before the
full evaluation; see scripts/closed_loop_eval.py).

Gates:
  2  domain_gap   reward estimator on real env frames vs env coverage (Pearson r)
  3  dream        differentiable dream() matches predict_future + grads are finite
  4  env_dream    dream from live env frames with executed actions, compared with
                  the realized frames at the checkpoint's future offsets, over many
                  anchors and seeds, in the exact closed-loop configuration
  5  mapper       ActionSpaceMapper round-trips and knot alignment
  6  baseline_rate  baseline success rate (results.json) against a reference value
                  (the policy's model card) with an exact binomial 95% CI

Usage:
    python scripts/closed_loop_gates.py --gate domain_gap --output_dir eval_output/gates
"""

import argparse
import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from models.config import action_offsets, future_offsets, history_offsets  # noqa: E402
from scripts.closed_loop_eval import (  # noqa: E402
    build_mapper,
    load_policy,
    load_predictor,
    make_env,
)
from scripts.refinement import FrameBuffer, GlobalLatentReward  # noqa: E402

DEFAULT_CHECKPOINT = "checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt"
DEFAULT_EMBEDDINGS = "embeddings/pusht_env_384_32"


def _autocast(device: torch.device):
    return torch.autocast(device.type, dtype=torch.bfloat16)


def _use_ema(args):
    return {"auto": None, "ema": True, "raw": False}[args.weights]


def rollout_policy_frames(env, policy, preprocessor, postprocessor, seed, max_steps=300,
                          return_states=False):
    """Run the baseline policy; return per-step (frame_96, coverage, action[, agent_pos]).

    frames[k] and states[k] are the observation before action k;
    frames[k + 1] is the observation after it (aligned with coverages[k]).
    """
    from lerobot.envs.utils import preprocess_observation

    torch.manual_seed(seed)
    obs, _ = env.reset(seed=seed)
    policy.reset()
    frames, coverages, actions = [obs["pixels"].copy()], [], []
    states = [np.asarray(obs["agent_pos"], dtype=np.float32)]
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
        states.append(np.asarray(obs["agent_pos"], dtype=np.float32))
        coverages.append(float(info.get("coverage", 0.0)))
        actions.append(action)
        if term or trunc:
            break
    if return_states:
        return frames, coverages, actions, states
    return frames, coverages, actions


def gate_domain_gap(args, device):
    """Pearson r between calibrated latent reward on env frames and coverage."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from reward.latent_reward import LatentReward

    predictor = load_predictor(args.checkpoint, device, use_ema=_use_ema(args))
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
    from reward.latent_reward import LatentReward

    predictor = load_predictor(args.checkpoint, device, use_ema=_use_ema(args))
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
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        a = actions.clone().requires_grad_(True)
        with _autocast(device):
            dreamed = predictor.dream(
                latents, actions=a, state=state,
                action_mask=torch.ones_like(a, dtype=torch.bool),
                state_mask=state_mask,
                denoise_steps=args.denoise_steps, use_grad_checkpointing=ckpting,
            )
        r = reward.calibrated(dreamed[:, -1]).mean()
        r.backward()
        g = a.grad
        peak_gb = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
        ok = g is not None and torch.isfinite(g).all() and g.abs().max() > 0
        print(f"Gate 3b (ckpt={ckpting}): grad finite/nonzero={bool(ok)} "
              f"|grad|max={g.abs().max().item():.2e} peak_mem={peak_gb:.2f} GB "
              f"({'PASSED' if ok else 'FAILED'})")


def gate_env_dream(args, device):
    """Dream from live env frames with the executed actions; compare with reality.

    Dream frame j corresponds to the real frame at t + future_offsets[j]
    (legacy layout: t + 3j), the actions are the executed actions at
    t + action_offsets[j], and the state is the recorded agent_pos at t, as in
    training and in closed_loop_eval. Metrics are averaged over
    --anchors_per_episode anchors in each of --episodes seeded rollouts, with
    the closed-loop configuration (denoise steps, weights, bf16 autocast).
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from reward.latent_reward import LatentReward

    predictor = load_predictor(args.checkpoint, device, use_ema=_use_ema(args))
    reward = GlobalLatentReward(LatentReward(args.embeddings_dir, device), predictor)
    policy, pre, post = load_policy(args.policy_id, device)
    mapper = build_mapper(device, predictor)
    env = make_env()

    cfg = predictor.config
    hist_offs, fut_offs, act_offs = history_offsets(cfg), future_offsets(cfg), action_offsets(cfg)
    h = len(fut_offs)

    cos_all, mse_all, rerr_all = [], [], []
    first_plot = None
    for ep in range(args.episodes):
        seed = 9200 + ep
        frames, coverages, actions, states = rollout_policy_frames(
            env, policy, pre, post, seed=seed, return_states=True
        )
        last_t = min(len(actions) - 1 - act_offs[-1], len(frames) - 1 - fut_offs[-1])
        if last_t < 0:
            print(f"  seed {seed}: episode too short ({len(actions)} steps), skipped")
            continue
        anchors = np.unique(np.linspace(0, last_t, args.anchors_per_episode).astype(int))
        for t in anchors:
            t = int(t)
            # Same as FrameBuffer: indices before the episode start repeat frame 0
            hist = torch.stack(
                [FrameBuffer.preprocess(frames[max(0, t + o)]) for o in hist_offs]
            ).unsqueeze(0).to(device)
            executed = torch.tensor(np.stack([actions[t + a] for a in act_offs]), dtype=torch.float32)
            model_actions = mapper.env_to_model_action(executed).unsqueeze(0)
            state_norm = mapper.env_to_model_state(torch.from_numpy(states[t])).unsqueeze(0)

            latents_hist = predictor.encode_history(hist)
            torch.manual_seed(seed * 1000 + t)
            with torch.no_grad(), _autocast(device):
                dreamed = predictor.dream(
                    latents_hist, actions=model_actions, state=state_norm,
                    action_mask=torch.ones_like(model_actions, dtype=torch.bool),
                    state_mask=torch.ones_like(state_norm, dtype=torch.bool),
                    denoise_steps=args.denoise_steps,
                )
            dreamed = dreamed.float()
            real = torch.stack([FrameBuffer.preprocess(frames[t + o]) for o in fut_offs])
            real_latents = predictor.encode_history(real.unsqueeze(0).to(device)).float()
            cos_all.append(torch.nn.functional.cosine_similarity(
                dreamed.flatten(2), real_latents.flatten(2), dim=-1)[0].cpu().numpy())
            mse_all.append((dreamed - real_latents).pow(2).mean(dim=(2, 3))[0].cpu().numpy())
            rerr_all.append((reward.per_frame(dreamed[0]) - reward.per_frame(real_latents[0])).cpu().numpy())
            if first_plot is None:
                first_plot = (t, seed, dreamed, real, coverages[t] if t < len(coverages) else None)

    if not cos_all:
        raise RuntimeError("Gate 4: no usable anchors")
    cos_all, mse_all, rerr_all = np.stack(cos_all), np.stack(mse_all), np.stack(rerr_all)

    out = Path(args.output_dir)
    out.mkdir(parents=True, exist_ok=True)
    t, seed, dreamed, real, cov = first_plot
    decoded = predictor._image_encoder.decode(dreamed)[0]  # [h, 224, 224, 3]
    fig, axes = plt.subplots(2, h, figsize=(2.2 * h, 4.6))
    for j in range(h):
        axes[0, j].imshow(((real[j].numpy() + 1) / 2).clip(0, 1))
        axes[0, j].set_title(f"real t+{fut_offs[j]}", fontsize=8)
        axes[1, j].imshow(((decoded[j].cpu().numpy() + 1) / 2).clip(0, 1))
        axes[1, j].set_title(f"dream t+{fut_offs[j]}", fontsize=8)
        axes[0, j].axis("off")
        axes[1, j].axis("off")
    fig.suptitle(f"Gate 4: dream from env frames (seed {seed}, anchor {t})")
    fig.savefig(out / "gate4_env_dream.png", dpi=120, bbox_inches="tight")

    n = len(cos_all)
    print(f"Gate 4 over {n} anchors ({args.episodes} seeds, {args.denoise_steps} denoise steps, "
          f"weights={predictor.checkpoint_info['weights']}):")
    for j in range(h):
        print(f"  t+{fut_offs[j]:>2}: latent cos {cos_all[:, j].mean():.3f} +- {cos_all[:, j].std():.3f}  "
              f"latent mse {mse_all[:, j].mean():.4f}  "
              f"reward err {rerr_all[:, j].mean():+.3f} (|.| {np.abs(rerr_all[:, j]).mean():.3f})")
    print(f"  saved {out / 'gate4_env_dream.png'} (first anchor), inspect visually")


def gate_mapper(args, device):
    """ActionSpaceMapper round-trips and normalization equivalence."""
    predictor = load_predictor(args.checkpoint, device, use_ema=_use_ema(args))
    mapper = build_mapper(device, predictor)

    x = torch.rand(100, 2, device=device) * 512.0
    rt = mapper.model_to_env_action(mapper.env_to_model_action(x))
    err = (x - rt).abs().max().item()
    print(f"Gate 5a: env->model->env round-trip max err = {err:.2e} px "
          f"({'PASSED' if err < 1e-3 else 'FAILED'})")

    # Equivalence with the training-time normalizer (Observation._normalize)
    from data.utils import Observation
    from scripts.closed_loop_eval import WM_DATASET, _to_norm_stat

    ns = (predictor.checkpoint_info.get("norm_stats") or {}).get("action")
    if ns is None:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        ns = LeRobotDatasetMetadata(WM_DATASET).stats["action"]
    stat = _to_norm_stat(ns)
    ref = Observation._normalize(x.cpu(), stat)
    ours = mapper.env_to_model_action(x).cpu()
    err = (ref - ours).abs().max().item()
    print(f"Gate 5b: mapper vs Observation._normalize max err = {err:.2e} "
          f"({'PASSED' if err < 1e-5 else 'FAILED'})")

    from scripts.refinement import layout_from_config

    policy, pre, post = load_policy(args.policy_id, device)
    layout = layout_from_config(
        predictor.config, policy.config.n_obs_steps, policy.config.n_action_steps,
        policy_horizon=policy.config.horizon,
    )
    print(f"Gate 5c: n_obs_steps={policy.config.n_obs_steps} -> knot indices {layout.knot_indices} "
          f"(horizon {policy.config.horizon}, executed window {layout.executed_slice()}, "
          f"optimized (executed window) {layout.window_mask('executed').tolist()}, "
          f"end-of-executed dream frame {layout.end_of_executed_frame()})")


def gate_baseline_rate(args, device):
    """Baseline success rate versus a reference value (exact binomial 95% CI).

    A silent error in the policy's normalization lowers the baseline and makes
    any refinement look better (review 1.14). Run the baseline condition
    first, then pass its results.json and the success rate reported on the
    policy's model card.
    """
    import json

    from scipy import stats as sps

    if args.results is None or args.reference_success is None:
        raise SystemExit("--gate baseline_rate needs --results and --reference_success")
    with open(args.results) as f:
        res = json.load(f)
    succ = [e["success"] for e in res["episodes"]]
    k, n = int(sum(succ)), len(succ)
    ci = sps.binomtest(k, n).proportion_ci(confidence_level=0.95, method="exact")
    ok = ci.low <= args.reference_success <= ci.high
    src = res.get("provenance", {}).get("policy_processors", "unknown")
    print(f"Gate 6: baseline success {k}/{n} = {k / n:.3f}, 95% CI [{ci.low:.3f}, {ci.high:.3f}], "
          f"reference {args.reference_success:.3f}, processors={src} "
          f"({'PASSED' if ok else 'FAILED'})")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--gate", choices=["domain_gap", "dream", "env_dream", "mapper", "baseline_rate"],
                        required=True)
    parser.add_argument("--checkpoint", type=str, default=DEFAULT_CHECKPOINT)
    parser.add_argument("--weights", choices=["auto", "ema", "raw"], default="auto",
                        help="world-model weights (match the closed-loop run)")
    parser.add_argument("--policy_id", type=str, default="lerobot/diffusion_pusht")
    parser.add_argument("--embeddings_dir", type=str, default=DEFAULT_EMBEDDINGS)
    parser.add_argument("--denoise_steps", type=int, default=5)
    parser.add_argument("--episodes", type=int, default=5)
    parser.add_argument("--anchors_per_episode", type=int, default=20,
                        help="env_dream: anchors per seeded rollout")
    parser.add_argument("--results", type=str, default=None,
                        help="baseline_rate: results.json of a baseline run")
    parser.add_argument("--reference_success", type=float, default=None,
                        help="baseline_rate: reference success rate (policy model card)")
    parser.add_argument("--output_dir", type=str, default="eval_output/closed_loop/gates")
    parser.add_argument("--device", type=str, default="cuda" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    device = torch.device(args.device)
    {
        "domain_gap": gate_domain_gap,
        "dream": gate_dream,
        "env_dream": gate_env_dream,
        "mapper": gate_mapper,
        "baseline_rate": gate_baseline_rate,
    }[args.gate](args, device)


if __name__ == "__main__":
    main()
