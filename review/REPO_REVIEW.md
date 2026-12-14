# Repository review: world-model planning and refinement for VLA policies

Scope: `models/`, `reward/`, `data/`, `scripts/` (closed-loop path read line by line: `closed_loop_eval.py`, `refinement.py`, `closed_loop_gates.py`, `analyze_closed_loop.py`, `recalibrate_reward_env.py`, `env_video_comparison.py`, plus `train.py`, `predictor.py`, `dit.py`, `tokenizer.py`, `encoder.py`, `latent_reward.py`, `goal_embedding.py`, `loader.py`, `utils.py`, the eval loaders and the SLURM launchers). `website/` and `docs/assets` were ignored. Nothing was executed against a GPU; claims marked "confirmed" are verified by reading the code (and, where noted, by a small reproduction or by the public dataset metadata of `n3puiol/pusht_synthetic_10k_lerobotv3` and `lerobot/pusht`).

Confidence labels: **confirmed** (follows directly from the code or a reproduction), **plausible** (mechanism is real, magnitude unmeasured), **speculative** (depends on artifacts or history not in the repo).

---

## Executive summary: top 5 issues

1. **The action and state embeddings are permutation invariant across dimensions (confirmed, high).** `ScalarTokenizer` adds the per-dimension embedding *after* a shared MLP, and `Predictor._embed_actions` / `_embed_state` then mean-pool over dimensions. The result is `mean_i MLP(a_i) + const`, so action `(x, y)` and `(y, x)` produce bit-identical tokens (reproduced: max abs difference 4e-16). On PushT, where x and y share the same [0, 512] normalization, the world model cannot tell a push toward `(266, 246)` from one toward `(246, 266)`, and the action gradient used by refinement is symmetric in the two coordinates. The same defect affects every dataset (LIBERO, DROID, Meta-World).
   `models/tokenizer.py:62-67`, `models/predictor.py:107-112`, `models/predictor.py:124-131`.

2. **Refinement mostly optimizes actions that are never executed (confirmed, high).** Knots are chunk indices `[1, 4, 7, 10, 13]` (env steps t..t+12), the reward is read from the last dreamed frame (t+12), but only chunk indices `[1:9]` (t..t+7) are executed before replanning. Knots at t+9 and t+12 receive gradient and drive the predicted improvement that gates acceptance, yet they reach the executed window only through 1/3 of one interpolated action.
   `scripts/closed_loop_eval.py:169-171`, `scripts/closed_loop_eval.py:249`, `scripts/refinement.py:221`, `scripts/refinement.py:240-244`.

3. **The reward model has not been validated for the job it does in the loop (confirmed design, high).** It is a goal/baseline projection on an 8-D spatially averaged CNN latent, calibrated by pooled Pearson r over on-policy frames, while refinement needs it to *rank candidate actions from the same state* on *dreamed* latents *off* the policy distribution. Acceptance (`r1 > r0 + 0.09`) is decided with the same diffusion noise used for optimization or selection, so the predicted gain is biased upward (optimizer's curse), and `mean_r_after` reports that biased number.
   `reward/latent_reward.py:53`, `scripts/recalibrate_reward_env.py:59-78,113-132`, `scripts/refinement.py:279-305,344-355`.

4. **The closed-loop study lacks the controls that would let a positive result be attributed to the world model (methodology, high).** There is no random-perturbation control at matched magnitude and trigger rate, no "trigger, then just resample the policy" control, no simulator-oracle upper bound, no compute-matched baseline, and no null run that checks pairing determinism. With N = 300 paired seeds, the McNemar test has roughly 25 to 50 percent power for a 5 percentage-point effect (see 2.6).

5. **Open-loop world-model metrics are computed on training data and on a different model than the closed loop uses (confirmed, high).** `full_eval.py` calls the last 20 percent of the dataset "held-out", but `train.py` trains on 100 percent of it and has no validation split at all. `evaluate.py` loads EMA weights while `closed_loop_eval.py` loads raw weights. `full_eval.load_model` drops `use_video_conditioning` and silently random-initializes the V-JEPA cross-attention for no-video checkpoints. The "best" checkpoint is chosen by a single mini-batch training loss and the previous best is deleted.
   `scripts/full_eval.py:110-138,175-183`, `scripts/train.py:305-313,666-684`, `scripts/evaluate.py:421-428`, `scripts/closed_loop_eval.py:75-79`.

---

## 1. Correctness bugs

### 1.1 [High, confirmed] Action/state tokenization cannot distinguish dimensions

`ScalarTokenizer.forward` computes `tokens = scalar_embed(x.unsqueeze(-1)) + dim_pos_embed(arange(D))` (`models/tokenizer.py:62-67`). `_embed_actions` then averages over D (`models/predictor.py:107-112`), giving

`e(a) = (1/D) * sum_i MLP(a_i) + (1/D) * sum_i E_i`.

The dimension embedding is an additive constant after the nonlinearity, so it carries no information about which value sat in which slot. A pure-Python replica of the module returns identical embeddings for `(0.3, -0.5)` and `(-0.5, 0.3)` (difference 4.4e-16). Same for `_embed_state` (`models/predictor.py:124-131`).

Failure scenario on PushT: synthetic-dataset action stats are min `[0, 0]`, max `[512, 512]` for both axes, so normalization is identical per axis. When the agent is near the x = y diagonal, the two candidate targets `(256+d, 256-d)` and `(256-d, 256+d)` are equally plausible given the frames and map to the same token, so the WM must average two opposite motions. For refinement, `d e / d a_x = MLP'(a_x)/2` and `d e / d a_y = MLP'(a_y)/2`, so near the diagonal the gradient can only move the target along the diagonal. For 7-D end-effector deltas (LIBERO, DROID) every permutation of `(dx, dy, dz, ...)` collides, which is much worse.

Fix: make dimension identity enter before or inside the nonlinearity, for example `MLP(concat(a_i, E_i))`, or skip per-dimension tokens and use `Linear(max_dim -> hidden)` over the zero-padded vector concatenated with the mask, or keep per-dimension tokens and feed them to attention instead of mean pooling. Add a unit test asserting `embed(a) != embed(a[..., ::-1])`. All checkpoints need retraining.

### 1.2 [High, confirmed] Optimized knots and the scored frame extend past the executed window

- `knot_indices = [chunk_start + skip*j]` = `[1, 4, 7, 10, 13]` for `n_obs_steps = 2`, `horizon_skip = 3`, `num_knots = 5` (`scripts/closed_loop_eval.py:169-171`).
- Executed slice: `chunk_env[1:9]` (`scripts/closed_loop_eval.py:249`), that is env steps t..t+7.
- Reward: `dreamed[:, -reward_frames:]` with `reward_frames = 1`, the dream frame at t+12 (`scripts/refinement.py:221`).
- `_apply_knot_deltas` interpolates; chunk index 8 receives `2/3 * d(knot 7) + 1/3 * d(knot 10)`, and knot 13 never touches an executed action (`scripts/refinement.py:240-244`).

Concrete failure: if the reward gradient is largest on the last two knots (likely, since they are closest in time to the scored frame), the optimizer reports `r1 - r0 > 0.09`, the chunk is accepted, but the executed change is the small part carried by knots 1, 4, 7. The policy then replans at t+8 and discards the intended continuation. The acceptance statistic therefore overstates what is executed.

Fix (pick one): (a) optimize only knots inside the executed window and hold the others at the policy's values; (b) score the dream frame that corresponds to the end of the executed window (index 2 or 3, i.e. t+6 or t+9), or average frames 1..3; (c) when a refinement is accepted, execute the whole refined horizon (or until the next knot past t+12). Log, per accepted refinement, the norm of executed versus non-executed deltas.

### 1.3 [Medium, confirmed] Adam with K = 5 turns gradient refinement into a sign perturbation at the trust-region boundary

On step 1 Adam's bias-corrected update is `lr * g / (|g| + eps)`, i.e. exactly `lr * sign(g)` per coordinate. With `lr = 0.02` and `max_delta = 15/256 = 0.0586`, three consistent steps hit the trust-region clamp (`scripts/refinement.py:289-298`). The *magnitude* of the dream gradient is discarded, so a tiny or bf16-noisy gradient moves every knot coordinate as far as a strong one. Combined with 1.1 and 1.2, a large share of "gradient refinements" are near-random corner perturbations that pass the accept gate because of 1.4.

Fix: use plain gradient ascent with a normalized step and backtracking line search on held-out noise, or keep the best iterate rather than the last, and log gradient norms. Report the distribution of `|knots - knots0|`; if it piles up at `max_delta`, the step rule is doing the work, not the gradient.

### 1.4 [Medium, confirmed] Acceptance and reporting reuse the optimization noise

`noise = dreamer.sample_noise()` is drawn once and used for `r0`, all K gradient steps and `r1` (`scripts/refinement.py:279-301`); best-of-N scores all 17 candidates with one noise and takes the max (`scripts/refinement.py:334-355`). Common random numbers are a good idea for *comparing* candidates, but the selected candidate has been fit to that particular noise sample. `r1` is an in-sample estimate, the 0.09 margin (justified by real-frame MAE) does not account for the max over 17 candidates or the adversarial fit, and `mean_r_after` in `aggregate()` (`scripts/closed_loop_eval.py:349-350`) inherits the bias.

Fix: re-score the final candidate and the original on M fresh noise draws (for example M = 4, batched) and accept on the mean difference with a margin derived from its standard error. Report this held-out `r_after` instead.

### 1.5 [Medium, confirmed] The trigger compares a real-frame reward to a dreamed-frame reward

`r_now = dreamer.current_reward(fb.current())` encodes the real current frame; `r0` is computed on a 5-step Euler dream (`scripts/closed_loop_eval.py:215-218`, `scripts/refinement.py:174-180,282-284`). The calibration was fit on real frames only. Any systematic shift between dreamed and real latents (5-step samples are smoother and mean-regressed) biases `r0 - r_now` and therefore the `stagnation` trigger (`scripts/refinement.py:139`) in one direction, regardless of task progress.

Fix: dream frame 0 corresponds to the current time t (see 1.6), so use `r_now := reward(dream[:, 0])` from the same dream. Both sides are then in the dream domain, and `|latent(dream_0) - latent(real_t)|` doubles as a free per-decision WM error check that can veto refinement when the model is clearly off.

### 1.6 [Medium, confirmed] Temporal alignment: the newest observation is never used, and actions are misaligned with frames

`create_lerobot_dataset` requests images at `range(-15, 15, 3)` and actions at `range(0, 15, 3)` (`data/loader.py:305-318`). History is offsets -15..-3; the first *predicted* frame is offset 0, which is the current frame. `FrameBuffer` replicates this exactly (`scripts/refinement.py:99-102`; `env_video_comparison.py:113-126` also aligns dream frame 0 with `frames[t]`), so train and eval are consistent. The design itself has three consequences:

- The current frame t and frames t-2, t-1 are never inputs. In a contact-rich pushing task the WM plans from a 0.3 s old view.
- Dream frame 0 depends on actions t-3..t-1 (already executed and known) which are not provided, while action at offset 12 cannot causally affect any predicted frame (frame 12 is observed before action 12 acts).
- `DiTBlock._get_conditioning` adds `actions_seq.mean(dim=1)` (the mean over *all* timesteps) to every frame's temporal-block conditioning (`models/dit.py:316-320`), so even frame 0 is conditioned on future actions despite the causal temporal attention (`models/dit.py:423`). The refinement gradient therefore flows from the scored frame into the non-causal knot at t+12, compounding 1.2.

Fix: retrain with history offsets `(-12, -9, -6, -3, 0)` and predicted frames `(3, 6, 9, 12, 15)` with actions at `(0, 3, 6, 9, 12)`, so action j precedes the frame it influences, and replace the time-mean conditioning with per-frame (causal) conditioning. Update `HISTORY_OFFSETS` from the checkpoint config instead of hardcoding it.

### 1.7 [Medium, confirmed by dataset stats] Mixed-dataset checkpoint uses inconsistent action/state normalization

`configs/pusht_best.yaml:11-21` trains the 768 model on the synthetic set plus `lerobot/pusht`. `NormStats.from_dataset` normalizes each dataset with its own min/max (`data/loader.py:329`, `data/utils.py:63-89`). Public stats: synthetic action min/max `[0, 0] / [512, 512]`; `lerobot/pusht` action min/max `[12, 25] / [511, 511]`. The same pixel target therefore maps to different normalized values: y = 256 is 0.0 under synthetic stats and -0.049 (about 12 px) under `lerobot/pusht` stats; y = 25 is -0.90 versus -1.0. At eval, `build_mapper` uses synthetic stats only (`scripts/closed_loop_eval.py:60,103-118`), so the 768 model sees a mixture it was trained with but a mapping matching only part of it.

Fix: normalize all PushT datasets with one shared stat (the env's [0, 512] box is the natural choice), and save the normalization stats used at training time inside the checkpoint so eval reads them from there instead of from a hardcoded `WM_DATASET`.

### 1.8 [Medium, confirmed] `full_eval.load_model` silently builds the wrong architecture

The config is rebuilt from a hand-picked subset of fields (`scripts/full_eval.py:110-123`) that omits `use_video_conditioning`, `image_channels`, `cnn_base_channels`, `secondary_image_keys` and `dino_repo`. `PredictorConfig.use_video_conditioning` defaults to `True` (`models/config.py:33`). For any checkpoint trained with `use_video_conditioning: false` and a 4-channel VAE (for example the PushT VAE runs), the model gains `vjepa_cross_attn`, `mod_vjepa`, `norm_vjepa` and `vjepa_context_fusion` modules that are missing from the checkpoint. `load_state_dict(strict=False)` only prints a count (`scripts/full_eval.py:134-138`). Because the residual gates are `(1 + g)` rather than adaLN-zero (`models/dit.py:408`), randomly initialized cross-attention is added at full strength, corrupting every metric. CNN checkpoints fail loudly instead (channel mismatch).

Fix: use one shared loader (see 3.1) that rebuilds `PredictorConfig` from all saved fields, and assert that every missing key belongs to a frozen pretrained submodule (`_image_encoder.vae.`, `_video_encoder.`).

### 1.9 [Medium, confirmed] EMA weights are evaluated open-loop but not closed-loop

PushT configs set `ema_decay: 0.999` (`configs/training/pusht.yaml:13`, `pusht_large.yaml:23`). `evaluate.py` swaps in `ema_shadow` by default (`scripts/evaluate.py:421-428`); `closed_loop_eval.load_predictor`, `full_eval.load_model` and `predictor_inference.load_predictor` ignore it. Reported prediction quality and the closed-loop model are different networks. Also, the CNN encoder's `latent_mean/std` buffers come from the raw model while EMA replaces its weights, a further mismatch.

Fix: pick one (EMA is usually better for sampling), apply it in the shared loader, and record which was used in `results.json`.

### 1.10 [Medium, confirmed] Best-checkpoint selection uses one mini-batch and deletes the previous best

At `step % save_interval == 0` the logging block runs first (since `save_interval` is a multiple of `log_interval`) and resets `accumulated_metrics = {}` (`scripts/train.py:668-679`). The checkpoint call then computes `sum([metrics['loss']]) / 1`, the loss of the last mini-batch at a random flow-matching time (`scripts/train.py:682-684`). If it is lower than `best_loss`, the previous "best" file is unlinked (`scripts/train.py:306-313`). Which checkpoints survive is therefore close to random, and `max_checkpoints` pruning on top of it (`scripts/train.py:340-352`) can leave no good one. There is also no validation set and no seeding anywhere in `train.py`.

Fix: hold out episodes (see 2.8), compute a fixed-noise, fixed-timestep validation loss every `save_interval`, select on that, and never delete checkpoints referenced by an experiment. Seed `torch`, `numpy`, `random` and the dataloader generator.

### 1.11 [Medium, confirmed] Gate 4 compares the dream to the wrong real frames and feeds an action as state

`gate_env_dream` labels and compares real frames at `t + 1 + skip*j` (`scripts/closed_loop_gates.py:210-214`), but dream frame j corresponds to `t + skip*j` (see 1.6 and `env_video_comparison.py:184-190`). It also passes `actions[t-1]` as the state (`scripts/closed_loop_gates.py:194-196`) instead of `agent_pos[t]`, which is what training and `closed_loop_eval` use. Its cosine similarity therefore measures a 1-step-shifted, wrongly conditioned dream.

Fix: compare against `frames[t + skip*j]`, use the recorded `agent_pos`, and report the metric over many anchors and seeds rather than one.

### 1.12 [Medium, confirmed code, plausible impact] Padding frames are trained on without masks

LeRobot clamps out-of-episode indices and returns `*_is_pad` flags; `Observation.from_dict` ignores them (`data/utils.py:155-170`). The synthetic set has 801,886 frames over 10,000 episodes (about 80 frames each), so roughly 15/80 of samples have padded history and 12/80 have padded future: about one third of training samples contain repeated frames, with the future ones teaching "the scene freezes while actions keep changing". History padding happens to match `FrameBuffer.reset` (repeat first frame), but future padding has no eval counterpart.

Fix: drop samples whose future is padded, or mask the flow-matching loss on padded future frames.

### 1.13 [Medium, plausible] CNN latent normalization freezes long before the encoder stops training

`CNNEncoder` freezes `latent_mean/std` after 2,000 updates (`models/encoder.py:80-82,135-151`) while the encoder keeps training on the reconstruction loss for 100k to 200k steps. The DiT target distribution keeps drifting after the freeze, and the per-channel standardization becomes stale. More importantly for the closed loop, reward anchors (`goal_embedding.pt`, `baseline_embedding.pt`) are only valid for the exact encoder weights they were computed with, and nothing records which checkpoint that was (see 3.4). Two 384/32 runs exist (`2026-06-11` in the SLURM launcher, `2026-06-14` referenced in `configs/model/pusht_cnn_large.yaml:4`); both produce 8-D latents, so mixing them would fail silently.

Fix: either freeze the encoder after a pretraining phase, or keep updating the stats and log their drift. Store the checkpoint path and a weight hash in `calibration.json` and assert it in `LatentReward`.

### 1.14 [Medium, plausible] Policy normalization is rebuilt from current hub stats rather than the saved processor

`load_policy` recomputes pre/post processors from `LeRobotDatasetMetadata("lerobot/pusht").stats` and patches the image mean/std to ImageNet values by hand (`scripts/closed_loop_eval.py:88-100`). The manual image patch shows the hub stats already diverged once from what the checkpoint was trained with; the same could hold for state or action min/max after dataset format conversions. A silent error here lowers the baseline and makes any refinement look better.

Fix: load the processors saved with the policy (`make_pre_post_processors(policy.config, pretrained_path=policy_id)`), and add a gate that checks the baseline success rate against the number on the model card within a binomial CI.

### 1.15 [Low, confirmed] Smaller bugs

- **Stale resume.** `closed_loop_eval.main` reloads any existing `ep_{seed}.json` without checking that it was produced with the same arguments (`scripts/closed_loop_eval.py:426-432`). Rerunning with a different `--theta` into the same directory silently mixes configurations. Store an args hash per episode and refuse mismatches.
- **Same-condition runs overwrite each other in the analysis.** `runs[name] = ...` keys by `aggregate.condition` (`scripts/analyze_closed_loop.py:65-68`), so two `refine` runs (for example a theta sweep) collapse to the last one with no warning. Key by path or a user-supplied label.
- **Calibration race.** `closed_loop_eval_768.sh:31-38` recalibrates if `calibration.json` is missing, and `recalibrate_reward_env.py:101-103` writes a stub calibration (`a = 1, b = 0`) before the real one. Three conditions submitted together can each start recalibrating, or one can start the eval while the stub is on disk. Run recalibration as a separate dependent job and write atomically (temp file + rename).
- **Viz markers misplaced.** `save_visualizations` places accept markers at `i * 8` where `i` indexes `chunk_stats`, which skips cooldown chunks (`scripts/closed_loop_eval.py:289-293`). Store the env step in `RefineStats`.
- **Knot layout not tied to the checkpoint.** `--horizon_skip`/`--num_knots` are CLI args (`scripts/closed_loop_eval.py:386-387`) independent of `predictor.config.horizon/horizon_skip`; the gate hardcodes `3*j for j in range(5)` (`scripts/closed_loop_gates.py:265`). Derive them from the config and assert `num_knots == horizon // horizon_skip`.
- **`torch.autocast("cuda")` hardcoded** in `Dreamer.score` (`scripts/refinement.py:210`) and the gates; with `--device cpu` it warns and silently runs fp32, so latency numbers from such a run are not comparable. Use `device.type`.
- **`strict=False` only counts missing keys** in every loader (`scripts/closed_loop_eval.py:79-84`, `scripts/evaluate.py:430`, `scripts/predictor_inference.py:74`). For CNN checkpoints the expected missing set is empty; assert that.
- **Hardcoded mutable checkpoint.** `closed_loop_eval_768.sh:26` evaluates `checkpoint_latest.pt`, a symlink that moves while the resumable 200k-step training continues. Pin a step.

---

## 2. Experimental methodology and scientific validity

### 2.1 [High] The reward has only been validated as a pooled, on-policy, real-frame correlate of coverage

What exists: Pearson r between calibrated reward and coverage over all frames of 10 held-out baseline-policy episodes (`scripts/recalibrate_reward_env.py:123-132`), threshold 0.7 (`scripts/closed_loop_gates.py:115`).

Why it is not enough:
- Pooled r is inflated by the shared within-episode trend (both quantities rise over time). It says little about whether the reward ranks two actions *from the same state*, which is the only thing refinement uses.
- Frames come from the baseline policy only (`recalibrate_reward_env.py:59-78`); refinement evaluates perturbed, off-policy futures, exactly where a learned reward is least reliable.
- The reward sees dreamed latents, not real ones.
- The state embedding is the spatial mean of a 14x14x8 latent (`reward/latent_reward.py:53`). Spatial averaging discards most of the T-block pose. A mean-pooled feature responds to how much of the green goal region is visible, which the T block covers but the agent disk also covers, so "park the agent over the uncovered goal area" is a plausible reward-hacking direction that the gradient can find.

Concrete fixes:
1. **Branching validation.** gym-pusht is deterministic given seed and action prefix, so from any state t one can replay `reset(seed)` plus the executed prefix, then execute K candidate chunks (policy samples and perturbations). Record true coverage at t+8 and t+12 and the WM-dreamed reward for the same candidates. Report within-state Spearman rank correlation and pairwise ordering accuracy. This is the single most informative diagnostic for the thesis.
2. **Realized versus predicted improvement.** For every accepted refinement in the eval, also simulate the unrefined chunk from a cloned env and log `coverage(refined) - coverage(original)` next to `r1 - r0`. Their correlation directly measures WM exploitation.
3. **Hacking probe.** Use `env.reset(options={"reset_to_state": ...})` to place the agent over the goal with the block elsewhere and check the reward.
4. Calibrate on dreamed latents of held-out rollouts, not on real frames, or at least report the dream-versus-real calibration offset.
5. Consider a reward that preserves spatial structure (for example a small regressor from the full latent grid to coverage, trained on simulator labels, with an ensemble for uncertainty).

### 2.2 [High] Missing controls and ablations

Each of the following isolates a different explanation for any observed gain:

| Control | Question it answers | Implementation sketch |
|---|---|---|
| Random perturbation, matched | Does *any* perturbation of a stuck diffusion policy help? | Same trigger and cooldown; on trigger, apply a random knot delta drawn from the empirical distribution of accepted refinement deltas (or random signs at `max_delta`), with an acceptance probability equal to the observed accept rate. |
| Trigger + policy resample | Is the WM useful as a detector of stuck states rather than as a planner? | On trigger, discard the chunk and resample the diffusion policy with fresh noise. |
| WM without threshold | Does the gating matter? | `--trigger absolute --theta inf --accept_margin -inf`. |
| Policy best-of-N | Do on-manifold candidates beat Gaussian perturbations? | Sample N chunks from the diffusion policy in one batch, pick by dreamed reward. |
| Simulator oracle | Upper bound for the perturbation family | Same candidates, scored by true coverage after a cloned-env rollout. |
| 2x2 factorization | Is the WM or the reward the bottleneck? | Dynamics {WM, simulator} x reward {learned latent reward on frames, true coverage}. |
| Compute-matched baseline | Is the gain worth its cost? | Give the baseline the same wall clock: replan every 4 steps instead of 8, or more DDPM steps, or policy best-of-N with a cheap heuristic. |
| Null refinement | Is pairing deterministic on this hardware? | Run `refine` with `accept_margin = inf`. It must match `baseline` exactly on every seed; any discordant pair reveals GPU nondeterminism that inflates McNemar's discordant count. |

### 2.3 [Medium] Hyperparameters appear tuned on the evaluation seeds (speculative)

`cooldown_chunks` is justified by "regressed pilot episodes" (`scripts/closed_loop_eval.py:200-202`), and `accept_margin`, `theta`, `trigger`, `max_delta_px` and the choice of `checkpoint_50000` (a mid-training checkpoint of a 100k run) all look post-hoc. The default `--seed_base 1000` is also the final-eval seed base (`slurm/closed_loop_eval.sh:27`). If pilots used the default, the final test reuses tuning seeds. Reward calibration seeds (9300+) and gate seeds (9100+, 9200) are properly disjoint, which is good.

Fix: reserve a tuning seed range (for example 5000 to 5199), freeze every hyperparameter and the checkpoint before running seeds 1000 to 1299 once, and state this in the thesis. Report the number of configurations tried.

### 2.4 [Medium] What the McNemar test can and cannot show

The exact test itself is implemented correctly (`scripts/analyze_closed_loop.py:36-42`). Caveats:
- Trajectories are identical until the first accepted refinement, so only episodes with at least one acceptance can be discordant. Report that count and success conditional on it; otherwise a large unaffected majority dilutes the effect.
- After divergence the diffusion policy is stochastic, so outcomes are only weakly paired. Several policy-noise replicates per initial state (for example 3 seeds x 300 states) with a mixed-effects logistic model, or a stratified (Cochran-Mantel-Haenszel) analysis, uses the data better.
- `analyze_closed_loop.py` runs all pairwise tests plus Wilcoxon tests without multiplicity control. Declare one primary comparison (refine versus baseline) and apply Holm to the rest.
- The bar chart shows unpaired Wilson intervals; the headline should be the paired difference with its bootstrap CI, which is already computed.

### 2.5 [Medium] The evaluated configuration is never evaluated open-loop

The closed loop uses 5 Euler steps, raw (non-EMA) weights, env frames resized from 96 to 224, and `agent_pos` as state. Open-loop numbers use 12 to 20 steps, EMA, and dataset frames with augmentation. Fix: run the aligned version of gate 4 over many anchors with exactly the closed-loop configuration and report latent error and reward error versus horizon.

### 2.6 [Medium] Sample size and power

Approximate McNemar sample size, `n = [z_{a/2} sqrt(psi) + z_b sqrt(psi - Delta^2)]^2 / Delta^2`, with alpha = 0.05 two-sided and power 0.8, where psi is the discordant-pair rate:

| psi (discordant rate) | Delta = 5 pp | Delta = 10 pp |
|---|---|---|
| 0.15 | about 470 pairs | about 115 pairs |
| 0.30 | about 940 pairs | about 233 pairs |

With 300 pairs, only effects of roughly 10 percentage points or more are reliably detectable. A null result at N = 300 is therefore weak evidence of no effect; say so, or increase N (env steps are cheap relative to the dream), or add policy-noise replicates.

### 2.7 [Medium] Confounds in the comparison of refine versus best-of-N

The two methods differ in perturbation magnitude (Adam sign steps near `max_delta` versus Gaussian `sigma = 0.05` clipped), in compute (K forward+backward passes with checkpointing versus one batched forward of 17), and in the size of the selection set (more candidates, larger optimizer's curse). Differences in success rate cannot be attributed to "gradient versus sampling" without matching at least magnitude and compute.

### 2.8 [High, confirmed] Train/eval leakage in open-loop metrics

`train.py` trains on every frame of every configured dataset (`scripts/train.py:825`, `data/loader.py:444-466`); no split exists. `full_eval.py` evaluates on "the held-out tail" defined as indices from 80 percent of the dataset (`scripts/full_eval.py:175-183`, default `--split_start 0.8` at line 794-795), which were trained on. `evaluate.py` and `evaluate_mean.py` sample the same training data. Additionally `create_lerobot_dataset` always enables random image augmentation (`data/loader.py:298-303`), so eval inputs and ground truth are randomly color-jittered and the metrics are not reproducible run to run. The goal/baseline embeddings of `reward/goal_embedding.py` were also computed from all episodes and then evaluated on episodes drawn from the same set.

Fix: split by episode index once (for example last 5 percent of episodes), pass the train episode list to `LeRobotDataset(episodes=...)` in training, use the held-out list in every eval script, and add an `augment: bool` flag that is false in evaluation.

---

## 3. Code quality and reproducibility

### 3.1 [Medium] Four divergent checkpoint loaders

| Loader | Config fields rebuilt | EMA | Missing-key policy |
|---|---|---|---|
| `scripts/closed_loop_eval.py:64-85` | all dataclass fields | no | count only |
| `scripts/evaluate.py:372-438` | subset, with fallbacks | yes (default) | count only |
| `scripts/full_eval.py:89-140` | small subset (bug 1.8) | no | count only |
| `scripts/predictor_inference.py:28-80` | all, with manual pops | no | count only |

This duplication directly caused 1.8 and 1.9. Move one `load_predictor(path, device, use_ema=...)` into `models/` with strict key checking, and import it everywhere. Similar duplication exists for `build_dataset` and `_to_uint8` across `evaluate*.py`, `full_eval.py` and the three `*_video_comparison.py` scripts, and for `HISTORY_OFFSETS` (`closed_loop_eval.py:61`, `env_video_comparison.py:43`).

### 3.2 [Medium] No tests

`pytest` is a runtime dependency (`pyproject.toml:21`) but the repo has no test functions. `scripts/test_action_conditioning.py` matches pytest's collection pattern, so `pytest` will try to import it (pulling lerobot and model weights) and either error or collect nothing. Highest-value tests, all cheap on CPU with a tiny `PredictorConfig`:
- tokenizer is not permutation invariant (would have caught 1.1);
- `ActionSpaceMapper` matches `Observation._normalize` and round-trips (turn gate 5 into a test);
- `FrameBuffer` offsets equal the loader's `delta_timestamps` history offsets for a given `horizon/horizon_skip`;
- `dream(noise=n)` equals `predict_future` with the same noise (gate 3a);
- the shared loader raises on unexpected or non-frozen missing keys;
- `mcnemar_exact` on a hand-computed table;
- `refine_gradient` respects the trust region and returns the input unchanged when not triggered.

Rename the diagnostic script to `diag_action_conditioning.py` or set `testpaths = ["tests"]`.

### 3.3 [Medium] Dependency pinning

- `lerobot` is an unpinned editable path (`pyproject.toml:37-38`). The closed loop depends on private lerobot internals (`policy._queues`, `diffusion._prepare_global_conditioning`, `conditional_sample(..., generator=)`, processor pipeline API), which change between releases. Record the exact lerobot commit in the README and, ideally, use a git source with `rev = "<sha>"`.
- `scipy` (used by `analyze_closed_loop.py`), `gym-pusht`, `lpips`, `scikit-image` and `imageio` are not in `pyproject.toml` and not in `uv.lock`; `lerobot` is declared without the `pusht` extra. The closed-loop pipeline cannot be reproduced from the lockfile.
- `requirements.txt` lacks hydra, accelerate, omegaconf and lerobot and is out of sync with `pyproject.toml`. Delete it or generate it from the lock.
- `[tool.hatch.build.targets.wheel] packages = ["models", "scripts"]` omits `data/` and `reward/`; a non-editable install breaks imports.

### 3.4 [Medium] Artifact provenance

`embeddings/`, `checkpoints/` and `eval_output*` are git-ignored, and none of the produced artifacts record their inputs. Concretely: `calibration.json` does not store the checkpoint it was computed with; `results.json` stores args but not the git commit, lerobot commit, or checkpoint hash. Add a small `provenance()` helper (git SHA, dirty flag, lerobot SHA, checkpoint path and SHA-256 of the state dict, embeddings dir hash) and write it into every JSON output.

### 3.5 [Low] Dead config and documentation drift

- Top-level `checkpoint_dir: /scratch/...` in `configs/pusht.yaml:28`, `configs/pusht_best.yaml:36`, `configs/config.yaml:249` and others is never read; `train.py:793` reads `cfg.training.checkpoint_dir` (default `checkpoints`). The comment in `slurm/scripts/train/pusht_best.sh` claims otherwise. Delete the dead key.
- `data/loader.py:1-234` is a commented-out copy of the module. Delete it (git has history).
- `docs/configuration.md:158-161` documents `horizon: 30, horizon_skip: 5` defaults; the actual default is 15/3 (`configs/config.yaml:241-242`). `docs/architecture.md:90-91` refers to `image_history_fusion`, which does not exist (`context_fusion` does). `docs/configuration.md:79` says EMA is disabled by default; all PushT configs enable it.
- README says image conditioning uses DINO/VJEPA2; every PushT closed-loop model uses a CNN encoder with `use_video_conditioning: false`. README's closed-loop snippet (`README.md:130-134`) omits the required `recalibrate_reward_env.py` step and the embeddings directory.
- `closed_loop_gates.py:276-279` and `recalibrate_reward_env.py:46-47` default to the old `predictor_pusht_1024_48` checkpoint and the anti-correlated `embeddings/pusht`; running the gates with defaults validates a different model than the one evaluated.
- Conda env name is `hallucinator` in the README and `hal` in every SLURM script.

---

## 4. Performance

All [Low] unless the eval budget is binding.

- **Re-encoding history every decision.** `encode_history(fb.history())` re-encodes 5 frames per chunk and `current_reward` encodes the newest frame again (`scripts/closed_loop_eval.py:212-218`). Encode each frame once on `push` and keep a latent ring buffer.
- **CPU preprocessing.** `FrameBuffer.preprocess` runs `F.interpolate` on CPU per env step and then copies to GPU (`scripts/refinement.py:81-97`). Move the uint8 tensor to the device first.
- **Gradient checkpointing at batch 1.** `use_grad_checkpointing=use_grad` (`scripts/refinement.py:219`) recomputes every block for a 384-wide model at B = 1, where memory is not a constraint. Disable it for small models; it roughly halves refinement backward cost.
- **Keep all iterates.** The K gradient iterates are scored only at the end; batching the final re-score with fresh noise (1.4) and keeping the best iterate costs one batched forward.
- **Static shapes.** The dream has fixed shapes per condition; `torch.compile(mode="reduce-overhead")` or CUDA graphs on `Dreamer.score` should cut Python overhead substantially for 5-step Euler at B = 1 or 17.
- **Throughput.** Episodes run sequentially in one process per condition. A `gym.vector` env with one seed per sub-env keeps pairing intact and batches the policy and the dream across episodes.
- **Training.** `find_unused_parameters=True` (`scripts/train.py:189`) adds an extra autograd traversal every step; it is only needed when secondary views are mixed, which PushT disables.

---

## What is already solid

- A dedicated `torch.Generator` for the policy keeps diffusion noise aligned across conditions (`scripts/closed_loop_eval.py:121-144,159-160`), which is the right way to make seeds pairable.
- Common random numbers across candidates in best-of-N and before/after scoring (good for comparison, see 1.4 for the remaining bias).
- `ActionSpaceMapper` is an exact affine replica of `Observation._normalize`; for the synthetic stats, `max_delta_px / 256` is exactly the right conversion (range 512 maps to 2).
- Reward recalibration uses disjoint seeds and a holdout, and the anti-correlation of the original embeddings was detected and documented.
- `dream()` reuses the training timestep clamp and is checked against `predict_future`.

---

## Prioritized action list

1. **Fix the tokenizer** (1.1), add the permutation test, retrain the PushT world model. Every downstream number depends on this.
2. **While retraining, fix the data alignment and hygiene**: history ending at the current frame with causal action conditioning (1.6), shared PushT normalization stored in the checkpoint (1.7), episode-level train/val split with augmentation off for eval (2.8), padded-future masking (1.12), validation-based checkpoint selection with seeding (1.10).
3. **Align refinement with execution**: optimize and score only within the executed window, or execute the refined horizon (1.2); replace Adam with normalized gradient steps plus best-iterate selection (1.3); accept on fresh-noise re-scoring (1.4); use dream frame 0 as `r_now` (1.5).
4. **Validate the reward where it is used**: within-state branching correlation, realized-versus-predicted improvement for every accepted refinement, agent-over-goal hacking probe (2.1).
5. **Add the controls**: null refinement (determinism), matched random perturbation, trigger + resample, simulator oracle, compute-matched baseline (2.2).
6. **Freeze the protocol** on separate tuning seeds, then run the final eval with enough pairs or replicates for the target effect size, one primary comparison and Holm correction for the rest (2.3, 2.4, 2.6).
7. **Unify checkpoint loading** with strict key checks and a single EMA policy (1.8, 1.9, 3.1); load the policy's saved processors and check the baseline against the model card (1.14).
8. **Reproducibility**: pin lerobot, declare scipy/gym-pusht/lpips/scikit-image/imageio, provenance in every output JSON, args hash on resume, atomic calibration in its own job, fix the analysis overwrite (3.3, 3.4, 1.15).
9. **Tests** for tokenizer, mapper, FrameBuffer offsets, dream equivalence, loader strictness, McNemar (3.2).
10. **Cleanup and performance**: fix gate 4 (1.11), dead config and docs drift (3.5), latent ring buffer and compiled dream (4).
