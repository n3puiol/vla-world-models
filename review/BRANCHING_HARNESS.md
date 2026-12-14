# Branching validation harness (PushT)

Date: 2026-12-14. Implements Phase 2 of `review/REWARD_IMPL_PLAN.md` (gates T0 to T4 of `review/REWARD_MODEL_OPTIONS.md` section 6, and the fix proposed in `review/REPO_REVIEW.md` 2.1). Code only: no GPU run has been made yet, so no numbers are reported here.

## What it does

The closed loop uses a reward to choose between action chunks from the same state, on dreamed futures. The harness measures exactly that. It samples anchor states from baseline-policy rollouts, executes 16 candidate chunks from each anchor in the simulator, follows each one with the baseline policy to the end of the episode, and dreams the same candidates with the world model. Any `RewardModel` can then be scored against the simulator's ground truth.

The same data is the ranking training set for the latent value head (Phase 3).

| File | Content |
|---|---|
| `envs/branching.py` | `Brancher` and `BatchPolicy` protocols, `SimBrancher` (env-agnostic batched continuation and rollouts), `PushTBrancher` (wraps `EnvReplayer`), `BranchRecord` (provisional schema), `split_by_seed`, `outcome_value` |
| `reward/metrics.py` | Within-anchor Spearman / Kendall, pairwise accuracy by true gap, top-1 regret, AUROC, noise-variance fraction, predicted-versus-realized gain, bootstrap CIs over anchors |
| `scripts/branching_validation.py` | `generate` (dataset) and `evaluate` (gate table for one reward) |
| `tests/test_branching.py` | Metrics on hand-built cases, CI coverage, splits, toy-env brancher, harness end to end with a stub env, stub policy and the tiny predictor; one real gym-pusht test (skipped without `gym_pusht`) |

## Commands

Defaults match the closed loop: `lerobot/diffusion_pusht`, the 384_32 checkpoint with EMA weights when present, 5 Euler steps, bf16 autocast, the end-of-executed-window reward frame, and a 15 px trust region.

### 1. Training data and measuring set

```bash
python scripts/branching_validation.py generate \
    --out_dir eval_output/branching/pusht_384_32 \
    --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt \
    --num_episodes 80 --num_anchors 200 --device cuda
```

This runs 80 baseline episodes on seeds 9400 to 9479, samples 200 anchors (about 67 per phase), and branches every anchor. The run resumes: finished anchors are skipped. `meta.json` stores a generation fingerprint (harness config, knot layout, history offsets, scored frames, Euler steps, bf16 setting, world-model state-dict hash, policy id, dreams on or off); a resumed or `--stage branch` call with any other value refuses to run, so one dataset never mixes anchors from two checkpoints or settings. Sharded version (for example 4 SLURM array tasks after one rollout job):

```bash
python scripts/branching_validation.py generate --out_dir eval_output/branching/pusht_384_32 --stage rollouts --device cuda
```

```bash
python scripts/branching_validation.py generate --out_dir eval_output/branching/pusht_384_32 --stage branch --shard_index $SLURM_ARRAY_TASK_ID --num_shards 4 --device cuda
```

`candidates.parquet` is written by whichever call finds every anchor done; rerun any `--stage branch` call once all shards finish if it is missing.

### 2. Baseline reward table (current `GlobalLatentReward`)

```bash
python scripts/branching_validation.py evaluate \
    --out_dir eval_output/branching/pusht_384_32 \
    --checkpoint checkpoints/predictor_pusht_384_32_2026-06-11/checkpoint_50000.pt \
    --reward global_latent --embeddings_dir embeddings/pusht_env_384_32 \
    --split test --gradient_refine --probes 20 --device cuda
```

Output: `eval_output/branching/pusht_384_32/reports/global_latent.md` and `.json`. Without `--gradient_refine` and `--probes`, evaluation only reads the cache and needs no policy or simulator. `evaluate` restores the dataset's Euler steps and scored frame (`--denoise_steps` / `--reward_frame` default to the recorded values, and a different explicit value is refused), refuses a world model whose layout, history, scored frames, Euler steps or state-dict hash differ from the recorded ones (`--allow_checkpoint_mismatch` relaxes only the hash), and checks the reward calibration as `closed_loop_eval.py` does.

Every reported gate number uses the test anchors. `--split all` is for debugging only.

## Dataset

### Anchors

- Seeds 9400 and up (the closed-loop convention reserves 9100+, 9200 and 9300+ for gates and calibration).
- Decision points are the policy's replanning steps (multiples of `n_action_steps` = 8). Phase = `t / episode_length` in thirds.
- Only decision points with a full executed window before the 300-step deadline qualify (`t + 8 <= 300`, which drops t = 296). The alternative, truncating the window at the deadline, would make `G_short` mean a different horizon for late anchors; excluding them keeps every label on the same footing, and `ground_truth` refuses such an anchor.
- One decision per (episode, phase), then an equal number per phase, preferring episodes with the fewest anchors so far. Failed episodes are kept, so failures appear in proportion to the baseline failure rate (`meta.json` records the count).
- Splits: 70 / 15 / 15 by episode seed (`split_by_seed`), so anchors of one episode never straddle splits.

### Candidates (N = 16 per anchor, fixed order)

| id | source | how |
|---|---|---|
| 0 | `policy_default` | the full chunk the baseline policy produced at t (it is what the episode executed) |
| 1 to 7 | `policy` | fresh policy samples from the same observation history |
| 8 to 13 | `perturb` | Gaussian knot perturbations of chunk 0, as `best_of_n` in `refinement.py` (sigma 0.05, clamped to the trust region, executed-window knots only, interpolated with `_apply_knot_deltas`) |
| 14 | `hold` | every action equals the current agent position |
| 15 | `reverse` | chunk 0 mirrored about the agent position |
| 16+ | `policy_sweep` | test anchors only: 24 more policy samples, so the best-of-N sweep reaches N = 32. Excluded from T1 / T2 |

### Ground truth

- `G_short`: coverage after the executed window (t + 8). `G_short_h12`: coverage at t + 12, executing the candidate's own later actions. `real_dense`: coverage at each dream offset.
- `G_out`: after the executed window, the baseline policy continues to the end of the 300-step episode, M = 3 times (batched over all candidates and seeds of an anchor). Per continuation, `outcome_value` is 0.5 + 0.5 (1 - steps to success / steps left at t) on success, else 0.5 x max coverage. Every success ranks above every failure, faster successes rank higher, and failures are ordered by progress, which avoids the massive ties a 0/1 success label gives with M = 3. `G_out` is the mean over the M continuations. The parts are stored as well: `success` (mean success), `G_out_final`, `G_out_max` and `G_out_steps_value` (the RECAP value 1 - steps / horizon, 0 on failure).
- Replay is exact: every restore replays `reset(seed)` plus the prefix and asserts the physical state (the `EnvReplayer` check), and the anchor itself is checked against the state recorded during the baseline rollout.

### Latents

Per anchor (`latents/anchor_<id>.npz`): history latents through the closed loop's `FrameBuffer`, the current latent, real latents at the dream offsets, re-encoded real latents (`encode(decode(z))`, for the domain-shift check), D = 4 dreams per candidate with one noise sample per draw shared by all candidates (common random numbers, as in the loop), the real frames at the dream offsets (96 x 96 uint8), the episode's first frame and the last 16 real frames up to t (`first_frame`, `history_frames`, the uint8 prefix a pixel judge needs), knots, prefix and the noise seed.

### Schema (provisional)

The value-head track had not published a schema, so `BranchRecord` in `envs/branching.py` defines one, tagged `branching-v0-provisional`. Required fields: `anchor_id`, `seed`, `t`, `candidate_id`, `source`, `chunk`, `real_latents`, `dream_latents`, `G_short`, `G_out`, `success`, `task`. Extra fields: `phase`, `split`, `G_short_h12`, `G_out_final`, `G_out_max`, `G_out_steps_value`, `real_dense`, `latent_file`, `latent_index`. In parquet the two latent arrays are replaced by `latent_file` + `latent_index` into the cache; `BranchRecord.from_row(row, np.load(latent_file))` restores them. **To reconcile** with the value-head loader before training.

## Gate metrics (`evaluate`)

All ranking metrics are computed inside each anchor on the 16 core candidates, then averaged over anchors with a 95% percentile bootstrap CI over anchors (2000 resamples). Anchors where the reward or the truth is constant are dropped from correlation means; the count is reported.

| Gate | What is reported |
|---|---|
| T0 | Success AUROC of the reward on the final frame of each baseline episode of the evaluated split's seeds (context: its first frame; pixel rewards get the real first frame as the prefix and the real final frame); static-video check: R(static future) - R(current), R(real default future) - R(static), and how often a static video scores at least as high as the policy's real future |
| Ceiling | Spearman(`G_short`, `G_out`) and Spearman(`G_short_h12`, `G_out`): how much a 12-step window can say about the outcome at all |
| T1 (real futures) | Spearman and Kendall vs `G_out`, `G_short`, `G_short_h12`; pairwise accuracy vs `G_out` in true-gap bins [0, .02), [.02, .05), [.05, .1), [.1, .2), [.2, 1]; top-1 regret next to the default chunk's and a random candidate's, P(top-1 truly beats the default) |
| T2 (dreams) | The T1 block for one noise draw (what the loop sees) and for the mean of the D draws; Spearman(R(dream), R(real)); noise-variance fraction; the {simulator, world model} x {true, R} table; R(re-encoded) - R(real) (the reconstruction control: re-encoded latents for latent rewards, the once-decoded real latents for pixel rewards) and R(dream) - R(real) |
| T3 | Best-of-16 selected on draw 0, predicted gain re-scored on draws 1 to 3 (fresh noise) versus realized gain in `G_out` and `G_short` (slope, correlation, sign agreement); N sweep over {2, 4, 8, 16, 32} with predicted reward of the selected chunk, its true `G_out`, random-of-N and the oracle; with `--gradient_refine`, K = 5 normalized-gradient steps (`refinement.gradient_ascent`) from every test anchor, fresh-noise predicted gain versus realized gain from new simulator rollouts, and the fraction of refinements at the trust-region edge |
| T4 | `reset_to_state` probes, each scored as a static future of itself: block on the goal (agent far), agent over the goal (block far), both away. Reports the reward per kind and P(agent over goal > both away), the hacking signature for a mean-pooled latent reward |

Notes on two cells:

- **World model x true.** No ground-truth coverage exists for a dreamed latent. The harness fits a ridge probe from real latents to coverage on the train anchors (lambda chosen on val) and reads coverage out of the dreams with it. Its own test R2 on real frames, and the same probe applied to real frames, are printed next to it, so the cell can be judged.
- **T0 AUROC** for a reward that scores progress relative to the current frame (a judge) uses the episode's first frame as context; for `GlobalLatentReward` it is simply the reward of the final frame.

## Compute estimate (PushT, defaults) [U]

Measured on an M-series laptop CPU: one gym-pusht step (physics + coverage) takes 0.13 ms; rendering one 96 x 96 observation takes 1.0 ms. Policy and dream timings below are estimates, not measured on a GPU.

| Part | Count | Estimate |
|---|---|---|
| Baseline rollouts | 80 episodes, batches of 20, at most 38 policy calls per batch | a few minutes |
| Candidate rollouts and replays | 200 x 16 x (prefix replay + 15 steps) | about 1 CPU-minute in total |
| Policy continuations | 200 x 16 x 3 rows (test anchors 40 x 3), about 15 to 37 batched policy calls per anchor; env steps about 3M in total (the plan's figure) | env side about 1 CPU-hour; policy side about 20 to 40 s per anchor on one GPU, about 1.5 to 2.5 GPU-hours |
| Dreams | 200 x 16 x 4 (test anchors 40 x 4), 5 Euler steps, batched per draw | minutes |
| Total `generate` | | about 2 to 3.5 hours on one GPU; sharding over 4 GPUs brings it under 1 hour |
| `evaluate` from cache | 30 test anchors | about a minute |
| `evaluate --gradient_refine --probes 20` | 30 anchors x (K = 5 gradient dreams + 3 continuations) | about 5 to 10 GPU-minutes |
| Disk | float32 latents (CNN 14 x 14 x 8 latent) | about 5 MB per anchor, about 1.2 GB in total; `--latent_dtype float16` halves the latents |

The `[branch]` log line prints seconds per anchor, so the first shard replaces this estimate with a measurement.

## Status and checks

- `pytest tests`: 76 tests pass (21 of them in `tests/test_branching.py`, including the real gym-pusht replay and probe test when `gym_pusht` is installed).
- `ruff check` passes on the new files.
- CPU smoke run of `generate` and `evaluate --gradient_refine --probes`: real gym-pusht, the real `lerobot/diffusion_pusht` config and processors through `LerobotBatchPolicy` (lerobot 0.4.3), but random policy weights (the weights were not in the local cache) and the tiny random predictor (no world-model checkpoint locally). Everything ran; the default chunk's replayed `G_short` matched the baseline episode's coverage exactly. The numbers are meaningless with random weights. On CPU with 5 policy denoising steps, an anchor took 8 to 50 s.
- Not run: anything on GPU, and the real 384_32 checkpoint.

## For the other tracks

- **LIBERO (`envs/libero_branching.py`).** Subclass `SimBrancher` and implement `_new_env`, `_reset`, `_step` (dense = predicate fraction, or 0 if not available), `_state`, `_dense`; override `_restore` with `sim.set_state()` plus the state check, instead of prefix replay. `bad_chunks` in the harness assumes absolute-position actions (PushT); LIBERO needs its own (zero delta, negated delta). `run_policy` mirrors the diffusion-policy replanning rule (`chunk_start`, `n_action_steps`), which pi0.5 also fits.
- **lerobot upgrade.** `LerobotBatchPolicy` in `scripts/branching_validation.py` uses the same private API as `closed_loop_eval.py` (`_queues`, `populate_queues`, `_prepare_global_conditioning`, `conditional_sample(generator=)`, `preprocess_observation`, `OBS_IMAGES` / `OBS_STATE`), in batched form. It needs the same port.
- **Value head.** Read `candidates.parquet` plus the latent cache. Train only on `split == "train"`; `source == "policy_sweep"` rows are test-only extras. A new reward plugs into `evaluate` through `REWARD_BUILDERS` in `scripts/branching_validation.py` (a builder `(args, world_model, device) -> RewardModel`).
