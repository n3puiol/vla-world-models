# Robometer judge and teacher labels (Phase 4.2 to 4.4)

Date: 2026-12-14. Code for phases 4.2 to 4.4 of `review/REWARD_IMPL_PLAN.md`. Nothing here has run on a GPU or with real weights; the tests mock the model and processor.

| File | Role |
|---|---|
| `reward/pixel_judge.py` | `RobometerJudge` (a `RewardModel`, best-of-N only), `LerobotRobometerBackend`, the `agreement()` veto helper |
| `scripts/label_with_teacher.py` | Teacher labels for LeRobot datasets (through lerobot's scoring workflow) and for the real branched frames of the branching harness |
| `scripts/robometer_real_frame_gate.py` | Gates T0 and T1 on real LIBERO frames; T1 reads the branching harness's generated dataset |
| `tests/test_pixel_judge.py` | 15 CPU tests, no downloads |

`reward/base.py` is unchanged.

## 1. lerobot v0.7.1 API, as used

Read from the `v0.7.1` tag: `src/lerobot/rewards/{__init__,factory,pretrained,scoring,prediction}.py`, `rewards/robometer/{configuration,modeling,processor,scoring}_robometer.py`, `datasets/scores.py`, `scripts/lerobot_score.py`, `configs/rewards.py`, `pyproject.toml`.

**Loading** (the same path as `lerobot-score`):

```python
from lerobot.configs import RewardModelConfig
from lerobot.rewards import make_reward_model, make_reward_pre_post_processors
cfg = RewardModelConfig.from_pretrained("lerobot/Robometer-4B", revision=rev)  # sets pretrained_path, pretrained_revision
cfg.device = "cuda"
model = make_reward_model(cfg)                     # RobometerRewardModel.from_pretrained, .to(device), .eval()
pre, _ = make_reward_pre_post_processors(dataclasses.replace(cfg, max_frames=None))
```

- The model is built empty from `cfg.vlm_config` (`AutoModelForImageTextToText.from_config`), then the single `model.safetensors` is loaded. `torch_dtype` defaults to `bfloat16`. The model is inference only, and the preference head is loaded but never queried.
- `RobometerConfig` defaults: `pretrained_path="lerobot/Robometer-4B"`, `base_model_id="Qwen/Qwen3-VL-4B-Instruct"`, `image_key="observation.images.top"`, `task_key="task"`, `max_frames=8`, `num_subsampled_frames=4`, `use_multi_image=True`, `use_per_frame_progress_token=True`, `progress_loss_type="discrete"` with 10 bins.
- The preprocessor loads the Qwen processor (`AutoProcessor`, so it fetches the Qwen3-VL processor files, not its weights) and adds Robometer's five special tokens.

**Processor input.** A flat dict `{image_key: frames, task_key: task}`:

- `frames`: `(B, T, C, H, W)` or `(B, C, H, W)`; `(T, H, W, C)` per sample is also accepted. uint8 passes through unchanged, and float values of at most 1.0 are scaled by 255.
- `task`: a string, or a list of B strings.
- With `max_frames` set, the step keeps only the **last** `max_frames` frames (`video[-max_frames:]`). For this reason the judge builds the preprocessor with `max_frames=None`, as `make_robometer_frame_scorer` does, and caps and subsamples itself.
- Each frame becomes a PIL image followed by a `<|prog_token|>`, after the prompt "The task for the robot is '{task}'. ... predict the task progress at each frame ...". The images are processed with `do_resize=False`. Whether `qwen_vl_utils.process_vision_info` still rounds the size to a multiple of the patch grid was not checked.

**Outputs.** `model.predict_progress(batch) -> RobometerOutput` with `progress` and `success_probability`, both `(B, T)` float in [0, 1].

- Progress is the softmax expectation over 10 bin centres. Success is the sigmoid of the success head.
- Every frame gets its own prediction, read at its `<|prog_token|>`. The backbone is a causal decoder, so frame i sees only frames 0..i.
- All B samples must have the same T (the per-sample outputs are stacked).

**Offline scoring.** `make_frame_scorer(model, batch_size)` gives a `RobometerFrameScorer`.

- For every frame i it scores the 4 frames `np.linspace(0, i, 4, dtype=int64)` and keeps the prediction at the last one.
- `score_dataset(dataset, scorer, name=...)` writes `<root>/scores/<name>.parquet` with the columns `index, episode_index, frame_index, robometer.progress, robometer.success_probability`.
- The scorer's provenance (checkpoint id and revision, scoring options) goes into the schema metadata key `lerobot.scores.info`.

**Version guard.** `lerobot.rewards` first appears in v0.6.0, and `scoring.py` and the `lerobot-score` CLI in v0.7.1. The v0.7.1 extra is `robometer = transformers, qwen-vl-utils, peft`. `require_lerobot_rewards()` raises an `ImportError` that names the installed version when lerobot is older than 0.6.0 or `lerobot.rewards` fails to import. The label script and T0 also need the v0.7.1 scoring and dataset API.

**Camera keys** (from each dataset's `meta/info.json` on the Hub). None of them matches the config default, so the scripts set the key:

| Dataset | Camera key | Size | fps | Episodes |
|---|---|---|---|---|
| `lerobot/libero_plus` | `observation.images.front` | 256 | 20 | 14,347 (2.24M frames) |
| `n3puiol/libero_failures_lerobot` | `observation.images.primary` | 224 | 10 | 1,000 (216k frames) |
| `lerobot/libero_10_image` | `observation.images.image` | 256 | 10 | 379 |

## 2. The judge

**Input.** The model sees, oldest first, at most 8 frames:

- `ctx.prefix_frames`: the episode's first frame plus 2 real history frames (`FrameBuffer.prefix_frames(n_history=2, stride=...)`);
- the decoded dream frames 0 to `last`, where `last = max(ctx.frame_indices)`.

If the sequence would be too long, the dream is subsampled first (dream frame 0 and `last` are kept), then the prefix (its first and last frames are kept). All frames are resized to the dream's size, or to `frame_size`, and stay uint8. `image_flip="180"` then rotates every frame. All B candidates go through one forward pass under `no_grad`; `max_batch` splits them if memory runs short.

**Score.**

- `progress_delta` (default) is progress at `last` minus progress at the current frame. The current frame is dream frame 0 by default, or the newest real frame with `current="prefix_last"`. The shared prefix gives identical predictions for every candidate, so only the dreamed part differs.
- `progress_last` is progress at `last`.
- `success_prob` is the success probability at `last`.

The full outputs of the last call are kept in `judge.last` for logging.

**Gradient guard.** The judge sets `differentiable = False`, so `refine("refine" | "null_refine", ...)` raises. This is tested with the tiny predictor.

**Veto.** `agreement(head_scores, judge_scores, original=0, chosen=None, margin=0.0)` takes the head's choice (by default the argmax of the head scores). It accepts the choice only if `judge[chosen] >= judge[original] - margin`. It also returns both gains and the head-versus-judge Spearman across candidates; `.execute` is the index to run.

**Points to know before closed-loop use:**

1. **`r_now` is 0 under `progress_delta`.** `refine()` scores dream frame 0 with `frame_indices=[0]` for its trigger, and the delta from a frame to itself is 0. An absolute trigger with this judge therefore fires either always or never. Use `progress_last` for the trigger, or a relative or always-on trigger. The ranking among candidates does not change.
2. **Orientation is shared.** The prefix (raw env frames from `FrameBuffer`) and the dream (the world model's training orientation) must already have the same orientation. `image_flip` rotates both and cannot fix a mismatch between them.
3. **`encode_current`** uses the world model's encoder (`predictor=...`), so that the Dreamer's `current_reward` can decode the frame again for the judge.
4. **Checkpoints.** `checkpoint=` takes any lerobot-format Robometer repository or a local directory. `aliangdw/Robometer-4B-LIBERO`, `-LIBERO-No-Fail` and `-LIBERO-Prog-Only` exist on the Hub but are **unverified**: their contents are unknown, and so is whether they have a lerobot `config.json` with `"type": "robometer"`.

## 3. Commands (GPU, after the lerobot >= 0.7.1 upgrade merges)

Run in the upgraded main environment with the robometer extra installed. The first run downloads `lerobot/Robometer-4B` (about 9 GB) and the Qwen3-VL processor files.

**Gate T0** (episode level, both orientations; about 200 episodes):

```bash
python scripts/robometer_real_frame_gate.py t0 --success-repo lerobot/libero_10_image --failure-repo n3puiol/libero_failures_lerobot --n-episodes 100 --image-flip both --out outputs/robometer_gate/t0
```

It writes `t0_flip_{none,180}_summary.json` and per-episode `*_rows.jsonl` files. Choose the orientation with the higher AUROC and VOC and the larger wrong-instruction drop, then hardcode it in the closed-loop config with a comment.

The two datasets differ in camera, resolution and fps, so the AUROC also contains a domain difference. `--frame-size 224` (the default) evens out the resolution only. Repeat T0 on pi0.5 rollouts, where successes and failures come from one pipeline, once they exist as LeRobot datasets.

**Gate T1** (needs a LIBERO branching dataset, phase 4.1). First generate the dataset with the branching harness (`feat/branching-harness`, `review/BRANCHING_HARNESS.md` there):

```bash
python scripts/branching_validation.py generate --out_dir outputs/branching/libero10
```

The flags for LIBERO are whatever that harness takes for its LIBERO `Brancher`. Then run the gate:

```bash
python scripts/robometer_real_frame_gate.py t1 --branching-dir outputs/branching/libero10 --split test --image-flip none --mode progress_delta --out outputs/robometer_gate/t1
```

What the gate reads from the dataset:

- `candidates.parquet` (or `rows/anchor_*.parquet` of an unfinished run): `anchor_id, candidate_id, source, G_out, G_short, task, split, latent_file, latent_index`.
- `latents/anchor_<id>.npz`: `first_frame`, `history_frames` (oldest first, ending at t) and `real_frames [Nc, h, H, W, 3]` (real futures at the dream offsets, offset 0 = t).
- The judge prefix is `first_frame` plus `--n-history` (2) frames spread over `history_frames`, with the newest kept. Each candidate's future is `real_frames[latent_index]`.
- By default only the core 16 candidates (`policy_default, policy, perturb, hold, reverse`) on `split == "test"` are scored. `--all-sources` adds the `policy_sweep` extras, and `--split all` uses every split. The policy default is the `policy_default` row.

Pass (plan 4.3): `pass_spearman` (the CI lower bound of the within-anchor Spearman with `G_out` is above 0) and `pass_top1` (regret minus random-of-N regret has a CI below 0). If T1 fails, Robometer stays an episode-level detector and teacher, and the judge condition is dropped.

**Teacher labels:**

```bash
python scripts/label_with_teacher.py dataset --repo-id lerobot/libero_plus --image-flip none --out labels/robometer_libero_plus.parquet
```

```bash
python scripts/label_with_teacher.py dataset --repo-id n3puiol/libero_failures_lerobot --image-flip none --out labels/robometer_libero_failures.parquet
```

```bash
python scripts/label_with_teacher.py dataset --repo-id local/pi05_libero_rollouts --root data/rollouts/pi05_libero10 --image-key observation.images.image --out labels/robometer_pi05.parquet
```

```bash
python scripts/label_with_teacher.py branching --branching-dir outputs/branching/libero10 --split all --out labels/robometer_branches.parquet
```

- Use the orientation chosen in T0 for `--image-flip`.
- `--episodes 0 1 2 ...` limits a run, and rerunning the same command resumes an interrupted one (lerobot stages scores episode by episode).
- Hub datasets are read into, and scored under, `$HF_LEROBOT_HOME/robometer_labels/<repo-id>/<commit sha>`. lerobot 0.7.1 does not sync metadata already present under an explicit root, so a shared directory could hold another revision than the one recorded. A run that cannot resolve the commit (offline, no sha given) stops unless `--root` names a local copy, which is used as is.
- The flip is part of the score's provenance, so lerobot refuses to resume a run that was started with the other `--image-flip`, and the export checks the stored flip again.
- Output columns: `episode_index, frame_index, progress, success_probability`. Datasets add `index`; branched frames add `anchor_id, candidate_id, future_index`.
- The dataset and checkpoint revisions are resolved to commit shas before loading. They are recorded in the parquet schema metadata (`teacher_labels`) and in `<out>.json`, together with the lerobot version, image key, flip and lerobot's own score provenance.
- Branched frames: each candidate's trajectory is `first_frame + history_frames + real_frames[latent_index][1:]`. The labelled frames are frame t and the future frames at the dream offsets (`future_index` 0 to h-1), each predicted from 4 frames spread over the trajectory up to it, as in lerobot's scorer. `episode_index` numbers the candidates. The harness's `meta.json` is copied into the label metadata.

## 4. Memory and latency (estimates, not measured)

All figures are **estimates** from the parameter count, the token counts and the paper's single-forward figure (0.6 to 1 s on an H200). Measure them: T1 logs `seconds` per anchor.

| Item | Estimate |
|---|---|
| Weights, bf16 | about 9 GB (Qwen3-VL-4B plus small heads) |
| Tokens per 224 px frame | about 50 (16 px patches, 2x2 merge: 7 x 7), so about 500 per 8-frame sequence with the prompt |
| Judge, N = 8 candidates, one forward | peak about 11 to 13 GB; 0.5 to 3 s per decision depending on the GPU (A100/H100 at the low end), including CPU-side PIL and tokenizer work |
| Judge, N = 16 | about 13 to 16 GB; roughly double the time; use `max_batch=8` on a 16 GB card |
| LIBERO episode, about 50 decisions at N = 8 | about 0.5 to 2.5 min of judge time |
| T0, 200 episodes x 3 forwards x 2 orientations | 10 to 30 min of GPU time, plus video decoding |
| T1, 80 anchors x 16 candidates | a few minutes for the judge (the simulator work happens earlier, in the harness's `generate`) |
| Labels, branched frames (80 anchors x 16 candidates x 5 frames) | about 6,400 predictions, well under 1 GPU-hour |
| Labels, `libero_plus` (2.24M frames, 4 frames per prediction, batch 32) | 10 to 25 GPU-hours, plus decoding every frame of every episode |
| Labels, `libero_failures` (216k frames) | 1 to 3 GPU-hours |

The judge and the world model can share one GPU of at least 40 GB. On a 24 GB card, keep N at 8 or less, and expect the judge plus the SD-VAE world model to be tight.

## 5. Reconciliation with the other tracks

- **Branching harness**: the gate and the labeller read the dataset written by `scripts/branching_validation.py generate` (format from the branching track's notes, schema `branching-v0-provisional`). If that schema changes, `load_branching_anchors()` and `read_candidates()` in the gate script are the only readers to update.
- **Metrics**: the gate imports `auroc, bootstrap_mean, kendall, spearman, top1` from `reward/metrics.py` when that module exists (it is on `feat/branching-harness`), and otherwise uses local copies with the same definitions. The tests pass with either version.
- **`evaluate` in the harness**: since `feat/branching-harness` commit b1ecf94, the harness's `evaluate` sets `ctx.task` and `ctx.prefix_frames` (first frame plus up to 16 history frames), so the judge can also run there through `REWARD_BUILDERS`. The judge cuts that prefix to its first frame, one middle history frame and frame t. PushT rows have no task, so the judge raises there by design.
- **Closed loop**: wiring `--reward robometer_judge` and `--veto robometer` into `scripts/closed_loop_eval.py` is phase 6, not done here. It must set `ctx.task` and `ctx.prefix_frames` (`FrameBuffer(raw_history=...)`) and handle point 1 of section 2.
