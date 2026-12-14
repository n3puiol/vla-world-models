# Implementation plan: hybrid reward (latent value head + Robometer judge)

Date: 2026-12-14. This plan builds on `review/REWARD_MODEL_OPTIONS.md` (the research), `review/VLA_CLOSED_LOOP_PLAN.md` (the LIBERO and pi0.5 setup) and the code as it stands after `review/FIX_LOG.md`.

## Decisions (fixed by the user)

| Topic | Decision |
|---|---|
| Labels for the latent head | Simulator ground truth is the main target; Robometer progress is an extra target and its own ablation |
| Task conditioning on LIBERO | Frozen text embedding of the instruction |
| Robometer integration | Upgrade the main environment to lerobot >= 0.7.1 (Python 3.12, transformers 5.x); no separate environment |
| Refinement modes | Both are main methods. Gradient refinement uses the latent head; best-of-N compares the head with the Robometer judge |

## Open choices (defaults used unless changed)

| Choice | Default | Alternatives |
|---|---|---|
| Frozen text encoder | `sentence-transformers/all-MiniLM-L6-v2` (384-d, about 23M params, fast, strong on paraphrases) | CLIP ViT-B/32 text tower (aligned with images, weaker on paraphrase); the Qwen3-VL text encoder inside Robometer (very large) |
| Ensemble size and pessimism | 5 heads, score = mean - 1.0 x std | 3 heads; k in {0, 0.5, 2} as an ablation |
| LIBERO dense short-horizon truth (`G_short`) | Fraction of BDDL goal predicates satisfied, if the API allows it; otherwise only `G_out` | Shaped distance from the target object to the target region |
| LIBERO suites for reward work | LIBERO-10 plus LIBERO-Plus perturbations (the same as the VLA plan) | All four standard suites |

---

## Phase 0. Prerequisites

Each step is a gate: don't start the next one until it passes.

**0.1 Commit the review fixes.** The working tree holds the uncommitted fixes from `FIX_LOG.md`. Commit them first, so the lerobot upgrade can be compared against a clean base and any regression can be traced to one change or the other.

**0.2 Record the pre-upgrade baseline.** Still on lerobot 0.4.3, run `closed_loop_eval.py --condition baseline` on 100 fixed seeds (5000 to 5099). Save the per-seed success and coverage. Also run `pytest tests`.

**0.3 Upgrade lerobot to >= 0.7.1 in the main environment.**
- `pyproject.toml`: `requires-python >= 3.12`; set the lerobot source to a pinned tag (`v0.7.1`) with the `pusht`, `libero`, `pi` and `robometer` extras. Check the exact extra names in that tag's `pyproject.toml`.
- Re-lock with `uv lock` and `uv sync`, then check that torch, diffusers and transformers resolve together. transformers 5.x may change the import paths used in `models/encoder.py` (V-JEPA2, DINOv3, SigLIP); fix them.
- Port the closed loop's use of private lerobot APIs: `policy._queues`, `populate_queues`, `_prepare_global_conditioning`, `conditional_sample(generator=)`, `make_pre_post_processors`, `preprocess_observation`, and `OBS_IMAGES` / `OBS_STATE`. Each one gets a test or a gate.
- Port `data/loader.py` to the dataset API of the new version (`delta_timestamps`, `episodes=`, `*_is_pad`).

**0.4 Post-upgrade gate.**
- `pytest tests` passes.
- The baseline run from 0.2 is repeated on the same seeds. The success rate must fall within the binomial CI of the pre-upgrade run. Report per-seed agreement; an exact per-seed match is not required, because diffusion sampling can change across versions.
- `lerobot/pi05_libero_finetuned` loads and runs one LIBERO episode.
- If the gate fails, look at the policy processors first (review 1.14).

**0.5 Make LIBERO dreams possible.** `Predictor.dream()` refuses video-conditioned checkpoints, and the LIBERO world model uses V-JEPA conditioning (`VLA_CLOSED_LOOP_PLAN.md` 2.3). Either pass in video features computed once from the real history frames, or retrain a LIBERO model with `use_video_conditioning: false` and `dim_aware_tokens: true`. The first is faster; the second matches PushT. This blocks Phases 4 and 5, but not Phases 1 to 3.

---

## Phase 1. Reward interface v2

Files: `reward/base.py` (new), `scripts/refinement.py`, `scripts/closed_loop_eval.py`, `tests/test_reward_interface.py` (new).

```python
@dataclass
class RewardContext:
    task: str | None                 # instruction; None on PushT
    task_embedding: Tensor | None    # [E], cached frozen text embedding
    current_latent: Tensor           # [N, C]: dream frame 0, or the real frame at t
    prefix_frames: Tensor | None     # [P, H, W, 3] uint8: first frame + subsampled real history (judges only)

class RewardModel(Protocol):
    differentiable: bool             # False: best-of-N only
    needs_pixels: bool               # True: the Dreamer decodes before scoring
    def score(self, dream_latents: Tensor, ctx: RewardContext,
              dream_frames: Tensor | None = None) -> Tensor: ...   # [B], higher is better
    def score_with_uncertainty(self, ...) -> tuple[Tensor, Tensor | None]: ...  # mean, std
```

- `LatentRewardAdapter` becomes `GlobalLatentReward(RewardModel)`. It keeps the existing frame selection (`reward_frame_indices`) inside itself, so current runs give identical numbers. Extend `test_legacy_equivalence.py` to cover this.
- `Dreamer.score` passes the whole dream `[B, h, N, C]` and the context. When `needs_pixels`, it decodes with the world model's decoder, under `no_grad`.
- `refine_gradient` raises if `differentiable` is False. `refine_best_of_n` and `policy_best_of_n` accept any reward.
- `FrameBuffer` also keeps the episode's first frame and a uint8 history ring for `prefix_frames`.
- A text-embedding cache: `reward/text_embed.py` embeds each instruction once per episode with the frozen encoder.

Done when: the existing tests and the legacy-equivalence test pass, and a stub non-differentiable reward is refused by the gradient path.

---

## Phase 2. Branching validation harness (gates T0 to T4)

This is the measuring instrument for every reward, and also the data generator for the ranking loss. Build it before any new reward.

Files: `scripts/branching_validation.py` (new), `envs/branching.py` (new; `PushTBrancher` wraps the existing `EnvReplayer`, and `LiberoBrancher` is added in Phase 4), `tests/test_branching.py`.

**Anchors.** S anchor states are sampled from baseline-policy rollouts on dedicated seeds (PushT 9400+). They are stratified by episode phase (early, middle, late) and include states from failed episodes. Defaults: 200 anchors on PushT; 10 per task on LIBERO.

**Candidates per anchor (N = 16).**
- The policy's own chunk.
- 7 more policy samples, with different noise.
- 6 Gaussian knot perturbations, as in `refine_best_of_n`.
- 2 deliberately bad chunks: hold position, and the reversed direction.

**Ground truth per candidate.**
- `G_short`: dense truth at the end of the executed window and at t+12. On PushT this is coverage; on LIBERO it is the predicate fraction or nothing.
- `G_out`: after the branch, the baseline policy continues to the end of the episode, M = 3 times. Record the mean success, the final coverage or progress, and the normalized steps-to-success. This Monte Carlo Q-value is the main label.

**Stored per candidate** (parquet plus a latent cache): `anchor_id`, `seed`, `t`, the candidate chunk, real frames at the dream offsets, real latents, dreamed latents for D = 4 noise draws, `G_short` and `G_out`. The dreamed latents use the exact closed-loop configuration: weights, 5 Euler steps and preprocessing.

**Metrics** (per reward, with a bootstrap CI over anchors):
- T0: success AUROC on real frames, the wrong-instruction drop (LIBERO), and the static-video check.
- T1: on real futures, within-anchor Spearman and Kendall against `G_out` and `G_short`. Also pairwise accuracy as a function of the true gap, and top-1 regret compared with the default chunk and with a random candidate. Plus the ceiling: Spearman between `G_short` and `G_out`.
- T2: the same on dreams, plus Spearman between `R(dream)` and `R(real)`. Then the 2x2 table {simulator, world model} x {true, learned reward}, and the domain-shift check between real, re-encoded and dreamed frames. Finally, the fraction of score variance that comes from noise.
- T3: predicted versus realized gain, scored on fresh noise. Then an N sweep over {2, 4, 8, 16, 32}, and K = 5 gradient refinement from each anchor, with true versus predicted gain.
- T4: gaming probes. On PushT, the agent over the uncovered goal and the block occluded. On LIBERO, the gripper at the target without the object, the object in the wrong receptacle, and the right motion under the wrong instruction.

**Splits.** Anchors are split by seed into train / val / test at 70 / 15 / 15. Ranking-loss training uses only the train anchors, and every reported gate number uses the test anchors.

Done when: the harness runs on PushT with the current `GlobalLatentReward` and produces the first reward table. Those numbers become the baseline the head must beat.

Compute estimate (PushT) [U]: 200 anchors x 16 candidates x (12 steps plus 3 continuations of up to 300 steps) is about 3M env steps, plus 3,200 x 4 dreams. The env steps are cheap; the policy continuations dominate. Batch them with a vector env, roughly 2 to 4 GPU-hours.

---

## Phase 3. PushT latent value head

Files: `reward/value_head.py` (new), `reward/train_value_head.py` (new), `configs/reward/pusht_head.yaml` (new), `tests/test_value_head.py`.

**Architecture** (`LatentValueHead`, about 1 to 3M params):
- Input: the dreamed frames chosen by `reward_frame_indices` (default: the end of the executed window, plus the last frame) and the current latent, each `[N, C]`.
- A linear projection C -> d (d = 128), plus learned 2D position embeddings and frame-role embeddings (current, end-of-window, last).
- 2 transformer encoder layers over all tokens. Pooling uses attention with a learned query; on LIBERO the query is computed from the text embedding (Phase 5).
- Outputs:
  - `value` (scalar, the main reward)
  - `success_logit`
  - `teacher_progress` (LIBERO only; an auxiliary output that is never used as the reward unless in the teacher ablation)
- Ensemble: 5 copies with different initializations and bootstrap resampling of anchors. `score = mean(value) - k * std(value)` with k = 1.

**Targets on PushT.** `value` is the coverage at the scored frame for regression, and `G_out` (Monte Carlo final coverage / success) for the ranking loss. `success_logit` is episode success.

**Training data.**
1. Real frames of baseline rollouts (on-policy), labelled with coverage.
2. Phase 2 branched candidates: real and dreamed latents, labelled with `G_short` and `G_out`.
3. Gaming-probe states from `reset_to_state`, labelled with their true coverage.
4. Optional round 2: run gradient refinement with the round-1 head on train anchors, label the refined candidates in the simulator, add them and retrain. This is the direct counter to gradient exploitation.

**Loss.**
`L = MSE(value, y) + BCE(success_logit, s) + lambda_rank * L_rank`.
`L_rank` is a pairwise logistic loss over candidate pairs from the same anchor whose `G_out` gap exceeds a margin. Start with lambda_rank = 1. Train on real and dreamed latents mixed 50/50, and give the dreamed latents the labels of their real counterparts.

**Checks.** The head stores the world-model checkpoint hash and the encoder weights used (EMA or raw), and refuses to load against a different world model. This uses provenance from `models/provenance.py`.

**Gate.** On the test anchors, T1 and T2 within-anchor Spearman with `G_out` must be clearly above the current reward, with CIs that don't overlap. The T3 realized gain must be positive, and T4 must not show the agent-over-goal hack.

**Closed loop.**
- Add `--reward {global_latent, value_head}` to `closed_loop_eval.py`.
- Tune on seeds 5000 to 5199, then run the final evaluation once on 1000 to 1299 for the conditions `refine`, `best_of_n`, `policy_best_of_n` and all the controls.

---

## Phase 4. Robometer on LIBERO: judge and teacher

Depends on Phase 0.3 (lerobot >= 0.7.1) and on the LIBERO env adapter from `VLA_CLOSED_LOOP_PLAN.md` 4.3.

**4.1 `LiberoBrancher`.** Clone and restore the robosuite simulator state (`env.sim.get_state()` / `set_state()`, or LIBERO's `set_init_state`; check the API). Also fix the `n_envs=1` init-state bug the VLA plan found, so anchors cover different initial states. Add a determinism assertion like the PushT replayer's.

**4.2 `reward/pixel_judge.py`: `RobometerJudge(RewardModel)`**, with `needs_pixels = True` and `differentiable = False`.
- Input: the first frame, 2 subsampled real history frames and the 5 decoded dreamed frames (8 frames, Robometer's maximum), plus the instruction.
- Score: progress at the last frame minus progress at the current frame, so the shared prefix cancels. The success probability is logged as well.
- Batch all N candidates in one forward pass.
- Image orientation: decide with gate T0 on real frames (flipped versus not), then hardcode it with a comment.

**4.3 Robometer gates first, on real frames only.** Run T0 and T1 on LIBERO anchors with real branched futures before any dream integration.
- If T1 within-anchor Spearman with `G_out` is not above 0, Robometer stays only as an episode-level success detector and teacher. The judge condition is then dropped, and the thesis reports that result.
- If it passes, run T2 on decoded dreams.

**4.4 Teacher labelling: `scripts/label_with_teacher.py`.** This wraps `lerobot-score` with `lerobot/Robometer-4B`. It labels:
- `lerobot/libero_plus`
- `n3puiol/libero_failures_lerobot`
- pi0.5 rollouts (stored as LeRobot datasets)
- the Phase 2 LIBERO real branched frames

It writes `(episode_index, frame_index, progress, success_probability)` to parquet, and pins dataset and checkpoint revisions.

---

## Phase 5. LIBERO latent value head

Uses the Phase 3 code, with the following added:

- **Task conditioning.** A frozen text embedding (default all-MiniLM-L6-v2, 384-d), cached per instruction. It is projected to d and used both as the attention-pooling query and as FiLM on the token projection.
- **Targets.**
  - `value`: a RECAP-style normalized steps-to-success, `1 - steps_to_success / H_max` on successful episodes and 0 on failures. On branched candidates, use the Monte Carlo `G_out`.
  - `success_logit`: episode success.
  - `teacher_progress`: Robometer progress at the scored frame.
- **Loss.** `MSE(value) + BCE(success) + lambda_rank * L_rank + lambda_teach * MSE(teacher_progress)`. The teacher is a separate output, so it can't distort the value scale.
- **Data.**
  - LIBERO-Plus demos, the failure dataset and pi0.5 rollouts (real and dreamed latents).
  - Phase 2 LIBERO branched anchors (ranking).
  - Teacher labels on all of the above.
  - Instruction paraphrases from the LIBERO-Plus language perturbations, as augmentation for the text input.
- **Ablations** (one training run each):
  - sim only (`lambda_teach = 0`);
  - sim + teacher (main);
  - teacher only, with `teacher_progress` as the reward and no simulator labels (the "no privileged information" variant);
  - task ID in place of text (to show what the text embedding buys on paraphrases);
  - no ranking loss;
  - no dreamed latents in training.
- **Gate:** the same as Phase 3, on LIBERO test anchors, reported per suite and per perturbation type.

---

## Phase 6. Closed-loop integration and experiments

Files: `scripts/closed_loop_eval.py` (or its LIBERO counterpart from the VLA plan), `scripts/analyze_closed_loop.py`.

- `--reward {global_latent, value_head, robometer_judge}`, plus `--veto robometer` (accept a head-driven refinement only if the judge does not rank the refined dream below the original).
- **Conditions per policy** (diffusion_pusht on PushT; pi0.5 on LIBERO / LIBERO-Plus):

| Condition | Reward | Role |
|---|---|---|
| baseline | none | reference |
| refine (gradient) | value_head | main method 1 |
| refine + veto | value_head, Robometer veto | hybrid (LIBERO) |
| policy_best_of_n | value_head | main method 2, head |
| policy_best_of_n | robometer_judge | main method 2, judge (LIBERO) |
| random-of-N | none | controls for the benefit of resampling alone |
| oracle_best_of_n | simulator | upper bound |
| existing controls (null_refine, random_perturb, resample) | | attribution |

- **Logging per decision:** predicted gain (fresh noise), the judge-versus-head disagreement, the ensemble std, and, in diagnostic runs, the realized gain from the brancher.
- **N sweep** for best-of-N: {2, 4, 8, 16}, for both the head and the judge. A rising predicted score with a flat or falling success rate is reported as reward hacking.
- **Statistics** as already implemented: paired McNemar on the primary comparison, Holm on the rest, task-stratified on LIBERO, and a bootstrap CI over tasks.
- **Latency table:** time per decision for the head, the judge with N = 8, and dreaming, so compute cost is reported next to success.

---

## Order of work and rough effort

| Step | Depends on | Effort [U] |
|---|---|---|
| 0.1 to 0.4 commit, baseline, lerobot upgrade, gate | none | 1 to 3 days, mostly the upgrade |
| 1 Reward interface v2 | 0.4 | 0.5 day |
| 2 Branching harness (PushT) + baseline reward table | 1 | 1 to 2 days + about 4 GPU-h |
| 3 PushT value head + gates + closed loop | 2 | 2 to 3 days + training (under 1 GPU-h per ensemble) + evals |
| 0.5 LIBERO dreaming (video features or retrain) | 0.4 | 1 day or a 48 h retrain |
| 4 LiberoBrancher, Robometer judge, real-frame gates, teacher labels | 0.4, 0.5 | 3 to 4 days + Robometer labelling (tens of GPU-h, estimate) |
| 5 LIBERO value head + ablations | 4 | 3 days + training |
| 6 LIBERO closed-loop experiments | 3, 5 | about 100 GPU-h (VLA plan estimate) + judge time |

PushT (Phases 1 to 3) can proceed while the LIBERO prerequisites (0.5, 4.1) are prepared.

## Risks

- **Short-window resolution.** T1 measures it directly, including the ceiling Spearman between `G_short` and `G_out`. If the ceiling is low, extend the lookahead by chaining dreams before tuning any reward.
- **The upgrade breaks the PushT baseline.** Gate 0.4 catches this. If the baseline shifts, report all PushT results on the new version only, and rerun the earlier conditions there.
- **Robometer fails on short branches or on dreams.** Gate 4.3 decides early, and the design still works without the judge: the head with simulator labels plus the teacher-free ablations.
- **The head is exploited by gradients.** Countered by the ensemble pessimism, round-2 adversarial data and the T3 check of predicted versus realized gain.
- **Simulator labels are privileged information.** State it in the thesis; the teacher-only ablation and the judge condition answer it.
- **Text encoder choice.** all-MiniLM is a default; if paraphrase robustness on LIBERO-Plus language perturbations is weak, try a CLIP text tower or a larger sentence encoder.
