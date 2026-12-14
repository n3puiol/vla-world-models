# Latent value head

Date: 2026-12-14. Implements the code of `review/REWARD_IMPL_PLAN.md` Phases 3 (PushT) and 5 (LIBERO). No head has been trained yet: real training needs the branching-harness tables (Phase 2).

| File | Content |
|---|---|
| `reward/value_head.py` | `LatentValueHead`, `ValueHeadReward` (the `RewardModel`), frame selection, world-model provenance check |
| `reward/value_dataset.py` | `ValueRow` (the table schema), table loading, `ValueDataset`, seed splits, bootstrap, anchor-grouped batches |
| `reward/train_value_head.py` | losses, within-anchor Spearman, ensemble training, Hydra entry point |
| `reward/text_embed.py` | `SentenceEmbedder` (frozen, cached), `TaskIdEmbedder` (ablation) |
| `configs/reward/pusht_head.yaml`, `configs/reward/libero_head.yaml` | training configs |
| `tests/test_value_head.py` | 33 CPU tests on synthetic data |

`reward/base.py` is unchanged.

## Architecture

**Inputs.** The current latent plus the dream frames in `ctx.frame_indices`, plus the dream's last frame. Each frame is an `[N, C]` grid: CNN `14x14x8` (N = 196) or SD-VAE `28x28x4` (N = 784). N must be a perfect square. `gather_inputs()` builds `[B, 1 + F, N, C]` and the frame roles, and training and scoring both call it. Without `ctx.current_latent`, dream frame 0 is used as the current state. When the context has no `frame_indices`, the head uses the frames it was trained with, which are stored in the checkpoint.

**One head** (`LatentValueHead`, `ValueHeadConfig`):
1. Per-channel normalization with the training-set mean and std. These are buffers saved with the head.
2. An optional `p x p` token merge (`token_patch`). `token_patch = 2` turns `28x28x4` into `14x14x16`, which is the LIBERO default and cuts the attention cost by 16x. On the CNN grid it turns `14x14x8` into `7x7x32`.
3. Linear `C·p² -> d` (d = 128). With a task embedding, FiLM `x * (1 + gamma) + beta` from the text embedding is applied here. It is zero-initialized, so it starts as the identity.
4. Learned 2D position embeddings (row + column) and frame-role embeddings: current, end-of-window, last.
5. Two pre-norm transformer encoder layers (4 heads, FF 4d, GELU) over all frames' tokens.
6. Attention pooling with one query. The query is a learned vector, plus a projection of the text embedding when there is one.
7. An MLP that outputs `value`, `success_logit` and `teacher_progress`. With `n_members = K > 1` (the shared-trunk ensemble) there are K such MLPs on the same trunk, and every output is `[K, B]`.

**Size.** With the defaults (d = 128, 2 layers, `token_patch = 1`) a head has about 0.49M parameters on the CNN grid and 0.63M on SD-VAE with a 384-d text input. The 5-copy ensemble is therefore 2.4M to 3.2M. One head is below the plan's 1M to 3M range; `model.n_layers=4` gives about 0.9M per head.

**Size sweep.** `model.d_model`, `model.n_layers`, `model.token_patch` and `ensemble.shared_trunk` are all CLI overrides, for example `model.d_model=64 model.n_layers=1 model.token_patch=2 ensemble.shared_trunk=true`. The defaults stay unchanged. The table gives parameter counts on the PushT grid (14x14x8, no task input):

| d_model | n_layers | token_patch | tokens per frame | params per head | 5 copies | shared trunk, 5 outputs |
|---|---|---|---|---|---|---|
| 32 | 1 | 1 | 14x14 = 196 | 19,523 | 97,615 | 24,399 |
| 32 | 1 | 2 | 7x7 = 49 | 19,843 | 99,215 | 24,719 |
| 32 | 2 | 1 | 14x14 = 196 | 32,227 | 161,135 | 37,103 |
| 32 | 2 | 2 | 7x7 = 49 | 32,547 | 162,735 | 37,423 |
| 64 | 1 | 1 | 14x14 = 196 | 73,859 | 369,295 | 91,791 |
| 64 | 1 | 2 | 7x7 = 49 | 74,499 | 372,495 | 92,431 |
| 64 | 2 | 1 | 14x14 = 196 | 123,843 | 619,215 | 141,775 |
| 64 | 2 | 2 | 7x7 = 49 | 124,483 | 622,415 | 142,415 |
| 128 | 1 | 1 | 14x14 = 196 | 286,979 | 1,434,895 | 355,599 |
| 128 | 1 | 2 | 7x7 = 49 | 288,259 | 1,441,295 | 356,879 |
| 128 | 2 | 1 | 14x14 = 196 | 485,251 | 2,426,255 | 553,871 |
| 128 | 2 | 2 | 7x7 = 49 | 486,531 | 2,432,655 | 555,151 |

`token_patch` barely changes the parameter count: only the input projection grows, from `8 -> d` to `32 -> d`. What it changes is compute. With 3 frames, the encoder attends over 588 tokens at p = 1 and 147 at p = 2, about 16x fewer attention pairs. A shared trunk costs one trunk plus four extra output MLPs, about 1/4 of five copies at d = 128. Its members share all features, so its ensemble spread is likely smaller than that of independent copies. Whether that spread still flags exploited dreams is an empirical question for gate T3.

**Reward** (`ValueHeadReward`): `differentiable = True`, `needs_pixels = False`.
- K heads (default 5). `score_with_uncertainty` returns the ensemble mean and std. `score = mean - k * std`, with default k = 1.
- `signal="value"` is the default. `signal="teacher_progress"` is the teacher-only ablation.
- The task embedding comes from `ctx.task_embedding`, or else from `ctx.task` through the stored text embedder.
- `encode_current` uses the world model's image encoder, the same way `GlobalLatentReward` does.
- The heads are frozen inside the reward. Gradients reach the dream latents, and through them the actions.

**Provenance.** A checkpoint stores `world_model = {state_dict_sha256, weights (ema/raw), path, step}`. This comes from `Predictor.checkpoint_info` (`models/checkpoint.py`) or from a `models/provenance.py` record. `ValueHeadReward.load(path, predictor=...)` (or `world_model=`) raises `ProvenanceMismatch` when the hash or the EMA/raw choice differs, and also when it has nothing to check against, unless `allow_unverified=True`. The checkpoint also stores the full training config, a `provenance()` record, the split seeds and the final metrics.

## Data schema (`reward/value_dataset.py:ValueRow`)

One parquet row per candidate future (branching harness), per on-policy frame (rollouts) or per probe state. `write_table(rows, path)` writes rows and `load_tables(paths)` reads them.

| Column | Type | Meaning |
|---|---|---|
| `anchor_id` | str | Decision state the candidate branches from. Ranking pairs are formed only within one anchor. Non-branch rows get a unique id. |
| `seed` | int | Env seed of the anchor's episode. Splits are by seed (70/15/15). |
| `candidate_id` | int | Index within the anchor (0 = the policy's own chunk). |
| `t` | int | Env step of the anchor. |
| `source` | str | `branch`, `rollout` or `probe` (informational). |
| `current_latent` | LatentRef `[N, C]` | Real frame at t, encoded by the world model's encoder. |
| `real_latents` | LatentRef `[h, N, C]` or null | Real future frames at the dream offsets (the `Predictor.dream` frame axis). |
| `dream_latents` | LatentRef `[D, h, N, C]`, `[h, N, C]` or null | Dreamed futures for the candidate's actions under the closed-loop settings, D noise draws. |
| `G_short` | float | Dense truth at the scored frame (PushT coverage; LIBERO predicate fraction if available). |
| `G_out` | float | Monte Carlo return after the branch (main ranking target). |
| `success` | float | Episode success in {0, 1}. |
| `teacher_progress` | float | Robometer progress at the scored frame. |
| `task` | str or null | Instruction (LIBERO). |

At least one of `real_latents` or `dream_latents` is required. A missing label is NaN, and every loss term masks its missing labels. Dreamed latents share the row's labels. A **LatentRef** is either an inline array or a string `"<file>[:<key>][#<index>]"`:
- `file` is `.npy`, `.npz` or `.pt`. Relative paths resolve against the table's directory, or against `data.latent_root` when it is set.
- `key` picks an entry of an `.npz` file or a dict `.pt` file.
- `index` picks one position along axis 0, so one shard file can hold many rows.

Prefer file references for real data. Inline arrays are written as nested lists, which works but is slow and large.

The world model that produced the latents is identified by a `provenance.json` next to each table (`models.provenance.provenance(model=predictor)`). `_resolve_world_model` checks it as follows:
- Every table needs a sidecar, unless an explicit shared record covers all tables (`world_model.provenance_json` or `world_model.fingerprint`) or `world_model.allow_unverified=true` is set.
- All records present must name the same world model, meaning the same state-dict hash and the same EMA/raw weights.
- When `world_model.checkpoint` is set (the Predictor the head will run with), it is hashed and compared with every table's record and with the shared record. A mismatch raises `ProvenanceMismatch`.
- The head is saved with the checkpoint's fingerprint, or else with the shared or table record.

## Training

```bash
python -m reward.train_value_head 'data.tables=[runs/branching/pusht/candidates.parquet]' world_model.checkpoint=<pusht_cnn.pt>
```

```bash
python -m reward.train_value_head --config-name libero_head 'data.tables=[...]' 'data.frame_indices=[<end_of_executed>]'
```

- **Loss:** `w_value·MSE(value, value_target) + w_success·BCE(success_logit, success) + lambda_rank·L_rank + lambda_teach·MSE(teacher_progress)`. `L_rank` is the mean of `softplus(-(v_i - v_j))` over pairs of the same anchor with `rank_target_i - rank_target_j > rank_margin` (default margin 0.05).
- **Targets:**
  - PushT: `value_target = G_short` (coverage) and `rank_target = G_out`.
  - LIBERO: both are `G_out`. Rollout rows put the normalized steps-to-success in `G_out`.
- **Mixing:** in training mode a row with both sources uses a random dream draw with probability `p_dream` (0.5), and the real future otherwise.
- **Splits:** unique seeds are permuted with `data.split_seed` and cut 70/15/15. Train, val and test never share a seed.
- **Splits:** seed counts per split use largest-remainder rounding. Each split with a positive fraction then gets at least one seed when there are enough seeds, so the counts are never negative (`split_counts`).
- **Ensemble:** two modes.
  - K copies (default): member m uses torch seed `1000·seed + m` and its own bootstrap resample of the train anchors.
  - `ensemble.shared_trunk=true`: one head with K output MLPs. Batches draw from all train anchors. Member m's loss weights each row by its anchor's count in member m's bootstrap resample, so an anchor drawn twice counts twice and an anchor never drawn is masked. The total loss is the mean over members.

  In both modes, batches are filled with whole anchors, at most `max_per_anchor` candidates each, so ranking pairs share a batch.
- **Selection:** each trained model keeps the epoch with the best val score of the configured `ensemble.signal`, averaged over the real and dream val sets.
  - For `value`, the score is the within-anchor Spearman against `rank_target`.
  - For `teacher_progress`, it is the within-anchor Spearman against the held-out teacher labels, so the teacher-only ablation never selects on simulator labels.
  - Without anchors that have varying labels, the score falls back to minus the MSE against the regression target.
- **Outputs:** `output_dir/value_head.pt` and `metrics.json`. Val and test metrics for both the real and the dream source include:
  - within-anchor Spearman of the ensemble mean, of the pessimistic score and of the members
  - value MSE
  - mean ensemble std
  - the selection score

  Evaluation uses dream draw 0.

**Ablations** (Phase 5), one run each on top of `libero_head`:

| Ablation | Overrides |
|---|---|
| sim only | `loss.lambda_teach=0` |
| teacher only | `loss.w_value=0 loss.w_success=0 loss.lambda_rank=0 ensemble.signal=teacher_progress` |
| task ID | `text.kind=task_id` (task list = instructions in the tables) |
| no ranking | `loss.lambda_rank=0` |
| no dreams | `data.p_dream=0` |
| pessimism | `ensemble.k` in {0, 0.5, 2}, or `ValueHeadReward.load(..., k=...)` without retraining |

## Tests

`tests/test_value_head.py` covers:
- shapes on both grids (with and without the token merge) and the parameter budget;
- gradients reaching only the scored dream frames;
- the ranking loss ordering a pair, and its masks;
- an ensemble std > 0 and `score = mean - k·std`;
- the `signal` option and task conditioning (mocked encoder);
- provenance on load (hash mismatch, EMA/raw mismatch, nothing to check against);
- the `RewardModel` isinstance check;
- seed splits, latent references, the parquet round trip, the 50/50 mixing and anchor batching;
- the text embedders, including lazy loading with a fake `sentence_transformers`;
- end-to-end training on synthetic data raising val within-anchor Spearman from the untrained level to above 0.6;
- task + teacher and task-ID training;
- composing the LIBERO config;
- one `refine` (gradient) and one `best_of_n` decision through `Dreamer` with the tiny world model;
- world-model resolution: a checkpoint against table sidecars, a missing sidecar, a shared record, and EMA vs raw;
- epoch selection on the configured signal, including a teacher-only run where the teacher labels disagree with the simulator;
- split counts that are never negative (3 seeds at 0.05/0.05/0.9 gives 1/1/1);
- one-pass anchor grouping (200k single-row anchors);
- the weighted losses (a count of 2 equals a duplicated row; 0 masks the row);
- shared-trunk training and reload, and the size-sweep overrides composed through Hydra.

## What remains

1. **Real training reads the branching-harness tables directly** (`scripts/branching_validation.py`). `from_harness_table` maps its per-anchor `.npz` latents (`latent_file`, `latent_index`) onto the `ValueRow` columns. The trainer reuses the table's `split` column (`data.split_source=auto`) and the scored frame recorded in `meta.json` (`data.frame_indices=auto`). It reads the provenance from `provenance.json`, or from the `provenance` entry of `meta.json`. The gaming-probe states and on-policy rollout frames of Phase 3 use the same schema (`source=probe` / `rollout`, a unique `anchor_id`).
2. **`data.frame_indices` must match the closed loop's `reward_frame_indices`.** `[3]` in `pusht_head.yaml` assumes future offsets `[0, 3, 6, 9, 12]` and `n_exec = 8`. Check it against `KnotLayout.reward_frame_indices("end_of_executed")` for the trained checkpoint. The LIBERO value is left `null` until the LIBERO layout exists.
3. **`r_now` semantics.** The loop's current-state query (`frame_indices=[0]`) makes the head read frames `{0, h-1}`, because the last frame is always added. With the head, `r_now` is therefore a value of the dreamed future, not of the current state alone. The trigger thresholds need retuning for the head in Phase 6, or the call needs `include_last=False` for that query.
4. **Closed-loop wiring (Phase 6)** is not done, because `scripts/closed_loop_eval.py` was off limits. It needs `--reward value_head --value-head <ckpt>` building `ValueHeadReward.load(ckpt, predictor=predictor)`, plus `ctx.task` / `ctx.task_embedding` on LIBERO.
5. **Gates T1 to T4** on the test anchors are run by the harness against this reward. The training metrics are only a sanity check.
6. **Memory.** `ValueDataset` preloads the scored frames. About 3,200 PushT candidates with 4 draws fit in a few hundred MB. Much larger LIBERO tables may need `data.storage_dtype=float16` or lazy loading.
7. **Optional round 2** (Phase 3, item 4): refine with the round-1 head on train anchors, label the refined candidates in the simulator, append them as rows and retrain.
8. **`sentence-transformers`** comes with the lerobot-upgrade track. The import is lazy, and the tests mock the encoder.
