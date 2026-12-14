# Closed-loop planning and refinement with a pretrained VLA: investigation and plan

Scope: how to extend the closed-loop loop in `scripts/closed_loop_eval.py` and `scripts/refinement.py` (today: `lerobot/diffusion_pusht` on PushT) to a pretrained VLA (pi0, pi0.5, SmolVLA, OpenVLA, OpenVLA-OFT) on a benchmark that already has a trained world model (WM). Nothing in the repo was modified; only this file was added.

Legend for external facts: **[V]** checked against a primary source (HF API, model card or `config.json`, official repo code or README, paper). **[S]** secondary source. **[U]** not verified, treat as an assumption to check in a pilot. Repo facts are cited as `file:line`.

---

## 0. Summary

- **Recommended start:** pi0.5 via the lerobot checkpoint `lerobot/pi05_libero_finetuned`, on LIBERO, using the repo's lerobot 0.4.3 dependency. Make LIBERO-Plus the main headroom benchmark, and add SmolVLA (or pi0) as a weaker second policy.
- **Why this fits the repo:**
  - The LIBERO WM was trained on `lerobot/libero_plus`. Its actions are the raw LIBERO 7-D delta-EEF commands and its state is the same 8-D vector that lerobot's LIBERO pipeline produces (section 2.1). pi0, pi0.5 and SmolVLA emit exactly that action space.
  - The repo already runs lerobot VLAs inside LIBERO (`data/libero/vla/episode_utils.py:16-138`).
  - pi0.5's flow-matching sampler accepts an explicit initial noise tensor, so best-of-N is just a batch of noises.
- **Blocking issues to fix before any VLA run:**
  1. `Predictor.dream()` refuses video-conditioned checkpoints (`models/predictor.py:448-451`), and the LIBERO checkpoint is video-conditioned (`configs/libero.yaml:2`, `configs/model/default.yaml`, `scripts/libero_video_comparison.py:10-13`).
  2. The reward is a single goal/baseline embedding pair (`reward/latent_reward.py:22-27`). That cannot represent 40 language-conditioned tasks.
  3. The eval loop hard-codes PushT in many places (section 2.3).
- **Headroom:** pi0.5 reaches about 96 to 98% on vanilla LIBERO. The WM, though, was trained on LIBERO-Plus data. LIBERO-Plus perturbations (light, background, sensor noise, layout, language, robot init) drop vanilla-LIBERO VLAs to about 7 to 80% [V, arXiv 2510.13626]. That gives a setting where the policy is out of distribution but the WM is not. On vanilla LIBERO, use LIBERO-10 (Long) plus weaker or degraded policies.
- **Top risks:**
  - The LIBERO WM may ignore actions. The Meta-World video-conditioned checkpoint did (`slurm/scripts/train/meta_novideo.sh:20-24` comment).
  - The reward may not rank candidates correctly. Best-of-N then reward-hacks [V, arXiv 2611.33398].
  - The dream lookahead is only 12 env steps (0.6 s), against tasks of 100 to 500 steps.

---

## 1. Pretrained VLA checkpoints for benchmarks with a trained WM

### 1.1 LIBERO checkpoints (existence checked via `https://huggingface.co/api/models/<id>`)

| Checkpoint | Status | Key config facts |
|---|---|---|
| `lerobot/pi05_libero_finetuned` | [V] exists; redirects to `lerobot/pi05_libero_finetuned_v044` | chunk_size 50; stored n_action_steps 50, but the docs evaluate with 10; 10 flow steps; bf16; MEAN_STD normalization for state and action; agentview + wrist (+1 empty slot); 224 internal resolution. Base: `lerobot/pi05_libero_base`. https://huggingface.co/lerobot/pi05_libero_finetuned_v044 |
| `lerobot/pi05_libero_finetuned_quantiles_v044` | [V] exists, undocumented | Quantile-normalized variant |
| `lerobot/pi0_libero_finetuned` | [V] exists; redirects to `lerobot/pi0_libero_finetuned_v044` | chunk 50; 10 flow steps; MEAN_STD. https://huggingface.co/lerobot/pi0_libero_finetuned_v044 |
| `lerobot/pi0fast-libero` | [V] exists (the underscore spelling `lerobot/pi0fast_libero` does not) | chunk 10; autoregressive FAST tokens |
| `lerobot/smolvla_libero` | [V] | chunk 50; n_action_steps 10; 10 flow steps; MEAN_STD; 0.45B params |
| `lerobot/smolvla_libero_plus` | [V] | Trained on a LIBERO-Plus LeRobot dataset (`pepijn223/libero_plus_lerobot`) |
| `lerobot/xvla-libero` | [V] | 20-D absolute ee6d action, chunk 30; needs `control_mode=absolute`. Used by `data/libero/vla/generate_episode.py:31,38` |
| openpi `gs://openpi-assets/checkpoints/{pi0_libero,pi0_fast_libero,pi05_libero}` | [V] | JAX/openpi stack; quantile norm for pi05 |
| `openvla/openvla-7b-finetuned-libero-{spatial,object,goal,10}` | [V] | One LoRA fine-tune per suite; single-step autoregressive |
| `moojink/openvla-7b-oft-finetuned-libero-{spatial,object,goal,10}` and `...-spatial-object-goal-10` | [V] | Chunk 8, parallel decoding, L1 head (deterministic), third-person + wrist + proprio, about 16 GB VRAM |
| NVIDIA GR00T N1.7 LIBERO (`nvidia/gr00t17-lerobot-libero_*`) | [V] exists | Not investigated further |

**Version caveat [U]:** the `_v044` suffix suggests these checkpoints were saved for lerobot 0.4.4. The repo locks lerobot 0.4.3 (`uv.lock:1108-1110`). Load each checkpoint once with 0.4.3 before anything else. If loading fails, bump the editable checkout to v0.4.4 or pin an older hub revision.

### 1.2 Reported LIBERO success rates (%)

| Model | Spatial | Object | Goal | Long (10) | Avg | Source |
|---|---|---|---|---|---|---|
| pi0.5, openpi @30k | 98.8 | 98.2 | 98.0 | 92.4 | 96.85 | [V] https://github.com/Physical-Intelligence/openpi/tree/main/examples/libero |
| pi0.5, lerobot (`pi05_libero_finetuned`, 10 eps/task) | 97.0 | 99.0 | 98.0 | 96.0 | 97.5 | [V] https://huggingface.co/docs/lerobot/libero |
| pi0, openpi @30k | 96.8 | 98.8 | 95.8 | 85.2 | 94.15 | [V] openpi README at commit 7cf5f60983 |
| pi0-FAST, openpi | 96.4 | 96.8 | 88.6 | 60.2 | 85.5 | [V] same commit |
| OpenVLA (LoRA, per suite) | 84.7 | 88.4 | 79.2 | 53.7 | 76.5 | [V] https://github.com/openvla/openvla |
| OpenVLA-OFT (per suite) | 97.6 | 98.4 | 97.9 | 94.5 | 97.1 | [V] arXiv 2502.19645 |
| OpenVLA-OFT (single combined policy) | | | | | 96.8 | [V] https://github.com/moojink/openvla-oft/blob/main/LIBERO.md |
| SmolVLA 0.45B | 90 | 96 | 92 | 71 | 87.3 | [V] arXiv 2506.01844, Table 2 |

No published success numbers exist for `lerobot/smolvla_libero`, `lerobot/pi0_libero_finetuned` or `lerobot/pi0fast-libero` [U]. Measure them in Phase A.

**Init-state caveat [V code, U impact]:** in lerobot 0.4.3, `LiberoEnv` ties each sub-env to `episode_index` and never advances `_init_state_id` on reset (v0.4.3 `src/lerobot/envs/libero.py` lines 147-148 and 293-298). lerobot main adds a `_reset_stride` (main `src/lerobot/sim/integrations/libero.py:209-211,381-382`). With `--eval.batch_size=1`, the documented "10 episodes per task" may therefore reuse a single init state. The same applies to this repo: `data/libero/vla/generate_episode.py:58-66` and the failure-dataset pipeline create `n_envs=1`, so every episode of a task starts from init state 0.

### 1.3 Meta-World

- **Checkpoint:** `lerobot/smolvla_metaworld` [V].
  - Trained on `lerobot/metaworld_mt50`, the same dataset as the repo's Meta-World WM (`configs/metaworld.yaml:8`).
  - 1 camera at 480x480, 4-D state, 4-D action, chunk 50.
- **Reported success:** SmolVLA 0.45B averages 57.3% (Easy 82.5, Medium 41.8, Hard 45.0, Very Hard 60.0) [V, arXiv 2506.01844]. That leaves plenty of headroom.
- **Caveat:** the video-conditioned Meta-World WM was found to ignore action content (`slurm/scripts/train/meta_novideo.sh:20-24`). Only a no-video checkpoint is usable.

### 1.4 Interface facts that matter for the loop

**Common LIBERO protocol**
- **Action:** `Box(-1,1,(7,))`, 6-D EEF delta plus gripper, under the default `control_mode="relative"` [V, lerobot docs and v0.4.3 env].
- **Gripper:** -1 opens, +1 closes. The settle action is `[0]*6+[-1]` [V].
- **Control and settling:** 20 Hz control. `num_steps_wait=10` no-op steps after reset [V].
- **Max episode steps:** lerobot uses spatial 280, object 280, goal 300, libero_10 520 (v0.4.3 `libero.py:88-94`). openpi, OpenVLA and OFT use 220 for spatial [V].
- **Images:** 256x256, rendered upside down.
  - lerobot 0.4.3 flips both axes in `LiberoProcessorStep` (`src/lerobot/processor/env_processor.py:45,59`, `torch.flip(img, dims=[2,3])`).
  - openpi and OFT do `img[::-1, ::-1]` [V].
- **State:** 8-D, `[eef_pos(3), axis_angle(3), gripper_qpos(2)]` (v0.4.3 `env_processor.py:68-75`).
- **Auto-reset:** in 0.4.3, `LiberoEnv.step` calls `self.reset()` itself on termination. The loop must break on `terminated` before reading the next observation.

**Per-model interface**

| | pi0 / pi0.5 (lerobot) | SmolVLA | OpenVLA | OpenVLA-OFT |
|---|---|---|---|---|
| Output | 7-D delta EEF, env units after the postprocessor | 7-D delta EEF | 7 tokens, one step; gripper rescaled to [-1,1], binarized, then **inverted** [V] | 8x7 chunk; same gripper post-processing as OpenVLA [V] |
| Executed per call | 10 in lerobot docs; openpi `replan_steps=5` [V] | 10 (checkpoint config) | 1 | 8 |
| Stochasticity | Initial Gaussian noise, shape `(B, chunk, max_action_dim=32)`; `sample_actions(..., noise=...)` [V v0.4.3 `modeling_pi05.py:780-804`] | Initial noise, `predict_action_chunk(batch, noise=...)` [V main] | Temperature sampling over tokens [V] | Deterministic L1 head; needs injected noise [U approach] |
| Normalization | MEAN_STD for state and action (lerobot checkpoints) | MEAN_STD | q01/q99 bounds | q01/q99 bounds |
| Inference memory | ">8 GB" (openpi README) [V]; about 3.3 to 3.6B params [S] | 0.45B | about 15 GB bf16 [U] | about 16 GB [V] |
| Throughput | [U]; measure | [U] | 4.2 Hz on A100 [V] | 71.4 Hz with wrist + proprio on A100 [V] |
| Software stack | lerobot (already a dependency) | lerobot | transformers + prismatic | Own repo; pinned transformers fork, so a separate env or process |

---

## 2. Interface fit with the existing loop

### 2.1 What the LIBERO WM was trained on

**Training data and keys**
- **Dataset:** `lerobot/libero_plus`, primary key `observation.images.front`, secondary views disabled (`configs/libero.yaml:7-13,39`).
- **Default keys:** `action_key='action'` and `state_key='observation.state'` (`scripts/train.py:728-735`).
- **Dataset metadata** [V, `https://huggingface.co/datasets/lerobot/libero_plus/resolve/main/meta/info.json`]:
  - fps 20, so one dataset frame equals one env control step.
  - 14,347 episodes, 2.24M frames, 40 tasks: the LIBERO-Plus perturbed variants of the 4 standard suites [V, lerobot `docs/source/libero_plus.mdx`].
  - Cameras `front` and `wrist` at 256x256.
  - `action` float32[7], `observation.state` float32[8].
- **Action stats** (`meta/stats.json`):
  - mean ≈ [0.066, 0.091, -0.092, 0.0, 0.006, -0.004, -0.035]
  - min/max: ±0.9375 for xyz; about -0.26 to 0.36 / ±0.375 / ±0.37 for rotation; ±1 for the gripper.
  - These are raw LIBERO OSC delta commands, the same units pi0, pi0.5, SmolVLA and OFT emit.
- **State stats:** consistent with eef pos, axis-angle (|value| near π, so a sign-wrap discontinuity exists) and gripper qpos ±0.04. This matches the lerobot LIBERO processor's state.

**Normalization and temporal windowing**
- **Normalization:** z-score followed by min-max on the z-scored range, clamped to [-1,1] (`data/utils.py:128-152`). `ActionSpaceMapper` replicates and inverts it exactly (`scripts/refinement.py:31-63`). It works unchanged for 7-D actions and 8-D state once fed `lerobot/libero_plus` stats.
- **Windowing** (`data/loader.py:305-318`, `configs/libero.yaml:37-38`):
  - Images at offsets `range(-15, 15, 3)`. History is the first `h = 5` frames (`-15..-3`); the future is `0, 3, 6, 9, 12` (`models/predictor.py:215,234-236`).
  - Actions at offsets `0, 3, 6, 9, 12`: the raw per-step action is **sub-sampled, not summed**. The WM sees 5 of the 15 deltas.
  - Consequences:
    1. The useful knots of a VLA chunk are indices `[0,3,6,9,12]` (chunk start 0, unlike the diffusion policy's `n_obs_steps-1`, `closed_loop_eval.py:169-171`).
    2. The WM only sees smooth chunks well. That holds for flow-matching VLAs but not for OpenVLA's single steps.
    3. The lookahead is 12 steps (0.6 s at 20 Hz).

**Conditioning and image encoder**
- **No language:** the predictor uses only images, actions and state (`models/predictor.py:188-279`). Dreams are task-agnostic, so the task must enter through the reward.
- **Video-conditioned checkpoint:** the LIBERO checkpoint uses VJEPA2. `configs/libero.yaml` uses `model: default`, which does not set `use_video_conditioning`, and the default is True (`models/config.py:33`, `scripts/train.py:775`). `scripts/libero_video_comparison.py:10-13` confirms the checkpoint `predictor_libero_1024_16_2026-06-17` uses video conditioning and therefore `predict_future`, not `dream()`.
- **Encoder alternative:** `configs/model/pi05.yaml` defines an encoder that reuses SigLIP from `lerobot/pi05_libero_finetuned` (`models/encoder.py:423-546`). If such a WM is trained, the WM and the policy share a vision tower, and a reward on SigLIP tokens is likely more semantic than mean-pooled SD-VAE latents. That WM has no decoder, so there are no decoded dream videos.

### 2.2 Compatibility of each VLA with the LIBERO WM

| VLA | Action-space match | Chunk vs WM knots (need 13 steps) | Best-of-N source | Gradient refine | Friction |
|---|---|---|---|---|---|
| pi0.5 (lerobot) | Exact (7-D relative delta, gripper ±1) | 50 ≥ 13 | Initial noise, batched | Post-hoc on knots, or guidance during denoising | Low: same lerobot stack as `data/libero/vla` |
| pi0 (lerobot) | Exact | 50 | Initial noise | Same | Low |
| SmolVLA (lerobot) | Exact | 50 | Initial noise | Same | Low; small model |
| OpenVLA-OFT | Exact after gripper post-processing | **8 < 13**: knots 9 and 12 do not exist | Gaussian perturbation, MC dropout, or the OFT diffusion-head variant [U] | Post-hoc | High: separate transformers pin, so it needs a policy server; WM knots must be padded (hold the last action) or masked per timestep, which was never trained |
| OpenVLA | Exact after post-processing | 1-step: a future chunk does not exist without future observations | Temperature | Only on the current action | High, and poorly matched to a chunk-level WM |
| X-VLA | **Mismatch**: absolute ee6d 20-D | 30 | Flow noise | Would need absolute-to-delta conversion through the current EEF pose | Medium; already wired in `data/libero/vla` |

### 2.3 What has to change in the current code

PushT-specific or blocking code, with locations:

1. **`dream()` blocks video checkpoints** (`models/predictor.py:448-451`). Pick one:
   - (a) Extend `dream()` with an optional `video_history` tensor and add `encode_video_history(history_images)`. VJEPA features depend only on observed history, not on actions, so they can be computed once per chunk (the training path does this in `embed_observations`, `predictor.py:147-151`) and broadcast over candidates. Gradients to actions are unaffected. Also pass it to `_diffusion_transformer` (currently `video_history=None`, `predictor.py:489`).
   - (b) Retrain LIBERO with `+model.use_video_conditioning=false`, as in `slurm/scripts/train/meta_novideo.sh`. That takes about 48 h on one RTX PRO 6000 (`slurm/scripts/train/libero.sh:3,9,21`).
   - Decide with the action-sensitivity gate (section 4.6, G2).
2. **PushT imports and policy loading** (`scripts/closed_loop_eval.py:33-41,88-100`): `gym_pusht`, `DiffusionPolicy`, and the ImageNet-stat override are PushT-only. Move them behind adapters.
3. **Hard-coded WM dataset** (`closed_loop_eval.py:60,103-118`): `WM_DATASET` must become a parameter (`lerobot/libero_plus`).
4. **Diffusion-specific chunk generation** (`closed_loop_eval.py:121-144`): `generate_full_chunk` uses DiffusionPolicy internals. Replace it with `PolicyAdapter.sample_chunk`.
5. **`run_episode` assumes PushT observations and metrics** (`closed_loop_eval.py:147-276`):
   - `obs["pixels"]` (165, 255) and `obs["agent_pos"]` (213); `env.reset(seed=...)` as the only episode identity (161).
   - `n_obs_steps`-based knots (167-171) and `max_delta_px / 256` (219).
   - `info["coverage"]` (257) and `env.render()` polylines (240-247).
   - All of these need an `EnvAdapter` (frame for WM, state for WM, dense progress, per-dim action bounds, episode key).
6. **PushT bounds in the refiners**: `refine_gradient` and `refine_best_of_n` default to `env_low=0, env_high=512` (`scripts/refinement.py:263-264,329-330`), and the call sites do not override them (`closed_loop_eval.py:222-235`).
   - LIBERO needs per-dimension bounds [-1,1] and a per-dimension **refinement mask**, so the gripper and possibly rotation dims can be frozen.
   - `_apply_knot_deltas` (`refinement.py:225-245`) is otherwise generic.
7. **Single global reward** (`scripts/refinement.py:142-222`): `Dreamer` takes one `LatentReward` (`reward/latent_reward.py:19-40`) with one goal and one baseline. It needs a task-conditioned reward interface: `reward.calibrated(latents, task_id)`.
8. **FrameBuffer orientation and warm-up** (`scripts/refinement.py:66-106`): it expects HWC uint8.
   - LIBERO raw frames must be flipped with `[::-1, ::-1]` to match the dataset. lerobot policies are trained on upright images and the env processor flips them, so `lerobot/libero_plus` is very likely upright too [U until G1].
   - The buffer is seeded with repeats of the first frame (`refinement.py:90-94`). For LIBERO, set `num_steps_wait=0` and run the 10 settle steps in the adapter to fill the buffer with real frames.
9. **Analysis keyed by `seed`** (`scripts/analyze_closed_loop.py:29-33,73-83`): it uses `max_coverage`. It needs an episode key `(suite, task_id, init_state_id, seed)`, task-stratified tests, and LIBERO metrics.
10. **PushT-only gates and recalibration** (`scripts/closed_loop_gates.py:24-68`, `scripts/recalibrate_reward_env.py`): both need LIBERO equivalents.

### 2.4 Chunking and timing

- **pi0.5:** each call returns 50 actions; the loop executes the first `n_exec = 10` (lerobot) or 5 (openpi). The WM scores knots `[0,3,6,9,12]`, so the dream covers the executed window plus 3 steps.
  - Refinement edits the knots and spreads the deltas over the whole chunk (`refinement.py:232-245`). Only indices 0..9 are executed, then the policy re-plans from a fresh observation.
- **Extending the lookahead (recommended ablation):** the dream output is exactly 5 latents at stride 3. That is the history format of the next dream. So `dream_chained(k)` can feed dream *i* as the history of dream *i+1*, with actions `chunk[15i : 15i+13 : 3]`.
  - Three chained dreams cover 45 of pi0.5's 50 actions.
  - State at the chained anchor is unknown. Options: integrate the position deltas, or use the null state token. The null token was probably never trained on `libero_plus`, because every sample has state [U].
  - Use chaining for best-of-N (no gradients); keep a single dream for gradient refinement.
- **OFT (chunk 8):** to reach 13 steps, hold the last action, or query the policy again from a dreamed observation (expensive, out of distribution). That is a reason not to start with OFT.

### 2.5 How refinement applies to each policy

1. **Gradient refinement (Algorithm 1, post-hoc):** policy-agnostic. It needs only the env-unit chunk. Use a trust region in env units per dimension.
   - The PushT `max_delta = 0.06` in normalized units corresponds to about 0.056 env units for xyz here, because the normalized span is about 2/1.875.
   - Under LIBERO's OSC scaling that is a few mm per step [U; read `output_max` from the robosuite controller config]. Start with the gripper dim frozen.
2. **Best-of-N with policy samples:** draw N initial noises and decode them as one batch.
   - Keep candidate 0 on the **same noise stream as the baseline**. Use a dedicated per-episode `torch.Generator`, as `closed_loop_eval.py:121-144,157-160` already does for DiffusionPolicy. Then condition C0 and candidate 0 coincide until the first accepted switch, which tightens pairing.
   - Accept a switch only if the reward beats candidate 0 by `accept_margin` (`refinement.py:353-355`).
   - Cost: the PaliGemma prefix is recomputed per batch element. Expanding the KV cache (`modeling_pi05.py:813-819`) is a later optimization.
3. **Hybrid:** best-of-N, then K gradient steps on the winner.
4. **WM-guided flow-matching denoising (stretch goal):**
   - In lerobot 0.4.3, `sample_actions` integrates from t=1 (noise) to t=0 with `x_{t+dt} = x_t + dt·v_t`, `dt = -1/num_steps`. It already routes each step through an optional `rtc_processor.denoise_step(...)` hook (`modeling_pi05.py:821-856`).
   - A custom processor can compute the clean estimate `x̂_0 = x_t - t·v_t`. Then map it (affine: policy unnormalize, then `ActionSpaceMapper`), dream, and return `v_t - λ·∇_{x̂_0} R`.
   - The mapping is fully differentiable. Apply it only on the last 2 or 3 of the 10 steps to bound cost.
   - Related: lerobot's existing RTC "guided" mode (inpainting a prefix) can **project a gradient-refined chunk back onto the policy manifold**. Pass the refined actions as `prev_chunk_left_over` with `inference_delay=0` and `execution_horizon≈15`.
5. **OpenVLA:** temperature sampling (RoboMonkey used T=1.0 [V]). **OFT:** Gaussian perturbation of the chunk, which is what `refine_best_of_n` already does with `sigma` (`refinement.py:344-349`).

### 2.6 Reward and goal for language-conditioned multi-task LIBERO

The current reward is VLM-RM style. It projects the mean-pooled latent onto the line between one baseline embedding (first frames) and one goal embedding (last frames) (`reward/goal_embedding.py:53-108`, `reward/latent_reward.py:42-63`).

**Why a single goal fails here**
- With 40 tasks, one goal embedding is meaningless.
- Mean-pooled SD-VAE latents are dominated by appearance: camera, lighting and background, which LIBERO-Plus varies on purpose. They are unlikely to tell "bowl on plate" from "bowl beside plate".
- PushT already showed the original anchors anti-correlated with true progress until they were recalibrated on env frames (`scripts/recalibrate_reward_env.py:1-17`).

**Options, in recommended order**

| Option | What | Pros | Cons |
|---|---|---|---|
| R1. Per-task goal/baseline embeddings | Group `lerobot/libero_plus` episodes by `task_index` (40) and compute `goal_embedding.pt` / `baseline_embedding.pt` per task. Calibrate per task against normalized time-to-success on held-out demos | Zero new models; reuses `LatentReward` unchanged (one instance per task) | Mean pooling plus perturbation averaging leaves a weak signal. Use it as the reference baseline reward only |
| **R2. Learned latent progress/success head (recommended)** | A small attention-pooling head over WM latent tokens `[N, C]`, conditioned on task (40-way embedding, or a frozen sentence or PaliGemma text embedding for paraphrase robustness). Targets: progress `t/T` on demos, plus success/failure on policy rollouts. Training data: `n3puiol/libero_failures_lerobot` (`slurm/scripts/libero_failure_dataset.sh:18`, `configs/libero.yaml:26-33`) and Phase A rollouts. **Train on dreamed latents too**, not only encoded real frames, to close the dream/real gap | Differentiable, so it works for both `refine_gradient` and best-of-N. Task-aware. Robust to appearance if trained across LIBERO-Plus variants | Needs about 1 to 2 days of engineering and a few GPU-hours. Risk of overfitting to demo timing |
| R3. Spatial-token goal matching | Per-task goal latent *tokens*; reward = negative distance on tokens rather than means | Cheap upgrade of R1 | Still appearance-sensitive |
| R4. VLM judge on decoded dreams | Decode with the VAE and ask a VLM whether the dream shows progress on the instruction | Language-native | Not differentiable, slow; best-of-N only; prior work already does this (FOREWARN) |

**Ground truth for validating the reward:** LIBERO tasks have BDDL goal predicates. The fraction of goal predicates satisfied gives a coarse dense progress signal for the env analogue of the PushT domain-gap gate. The exact API (`env._env.parsed_problem["goal_state"]`, `_eval_predicate`) is [U]; check it in the LIBERO source.

---

## 3. Recommendation

### 3.1 Which VLA first

**Start with pi0.5 (`lerobot/pi05_libero_finetuned`) on LIBERO.** Then add SmolVLA (`lerobot/smolvla_libero`, LIBERO-10 71% in the paper) or pi0 (`lerobot/pi0_libero_finetuned`, openpi LIBERO-10 85.2%) as a weaker policy through the same adapter.

**Reasons**
1. **Action space identical to the WM's.** No conversion is needed beyond `ActionSpaceMapper` with `lerobot/libero_plus` stats.
2. **Infrastructure already exists:**
   - `make_policy` / `make_pre_post_processors` / `make_env_pre_post_processors` (`data/libero/vla/generate_episode.py:58-83`, `episode_utils.py:16-47`)
   - a full LIBERO rollout loop (`episode_utils.py:50-138`)
   - the pi0.5 SigLIP encoder for the WM (`models/encoder.py:423`)
3. **Cheap, controllable stochasticity:** `sample_actions(noise=...)` (v0.4.3 `modeling_pi05.py:780-804`) gives best-of-N with paired noise streams.
4. **Long chunks:** the 50-step chunk covers the WM's 13-step knot window and allows chained dreams.
5. **Harness validation:** lerobot publishes a reproduction (97.5% avg) to check the custom loop against.
6. **Guided denoising has a home:** the RTC hook in `sample_actions` is the obvious place for WM guidance.

**Why not OpenVLA-OFT first:** it is strong (97.1%) and has a public harness. But it needs a pinned transformers fork, so a separate process. Its deterministic L1 head gives no native best-of-N. Its 8-step chunk under-fills the WM's 13-step knot window. Keep it as a stretch "different-architecture" policy served over a socket.

**Why not OpenVLA:** single-step outputs do not fit a chunk-level WM. **Why not X-VLA:** absolute ee6d actions do not match the WM's delta actions.

### 3.2 Getting headroom

pi0.5 at 96 to 98% on vanilla suites leaves too few failures. Detecting even +3 pp would need over 1000 paired episodes (section 4.5).

| Strategy | Expected baseline | Notes |
|---|---|---|
| **H1. LIBERO-Plus (primary)** | Single-dimension results for vanilla-LIBERO policies [V, arXiv 2510.13626 Table 1]. pi0: camera 15.8, robot-init 6.6, language 61.0, light 79.6, background 78.5, noise 79.4, layout 70.4. OpenVLA-OFT: 59.7 / 37.2 / 81.5 / 85.8 / 92.4 / 76.7 / 77.1. pi0.5 is not in that table [U] | **The WM was trained on `lerobot/libero_plus`, so these variants are in-distribution for the WM and out of distribution for a vanilla-LIBERO policy.** This is the cleanest thesis story. Prefer categories with 40 to 85% baseline (light, background, noise, layout, language). Camera and robot-init are too broken for small refinements to fix; report them, but do not make them primary. Requires the LIBERO-Plus fork, which **replaces** `libero` in the Python env [V lerobot docs], and the `is_libero_plus` init-state handling that exists only in lerobot main (`sim/integrations/libero.py:85-123`). Use a separate conda env and port those 40 lines |
| H2. LIBERO-10 (Long) | pi0.5 92.4 to 96; pi0 85.2; SmolVLA 71 | Vanilla benchmark, 500 paired episodes (10 tasks x 50 init states) |
| H3. Weaker or degraded policies | SmolVLA 5k-step fine-tune: 54.1% on 40 LIBERO tasks [V, Verify-Act-Distill, arXiv 2610.14885] | Train SmolVLA briefly (0.45B, cheap) or use early checkpoints. Shows that gains shrink as the policy improves |
| H4. Fewer policy denoising steps | [U] | `num_inference_steps` 10 → 2 or 1. Cheap knob; makes chunks noisier and gives best-of-N something to select among |
| H5. Disturbances | [U] | Paired action noise or pushes at fixed steps, reusing the `perturb_prob/perturb_scale` logic (`data/libero/vla/episode_utils.py:112-113`). Tests recovery. More artificial |
| H6. LIBERO-PRO | Near 0% for position and task perturbations [V, arXiv 2510.03827] | Too hard for refinement; a mention only |

**Suggested framing:** "a WM trained on broader data refines a policy trained on narrower data". Back it with a matched-data control using `lerobot/smolvla_libero_plus`, where the policy has seen the same data as the WM.

---

## 4. Implementation plan

### 4.1 New and changed files

All files are new unless marked changed.

| File | Purpose |
|---|---|
| `planning/policies.py` | `PolicyAdapter` protocol plus `DiffusionPolicyAdapter` (wraps today's `generate_full_chunk`, `closed_loop_eval.py:121-144`), `LerobotFlowVLAAdapter` (pi0, pi0.5, SmolVLA), and `RemotePolicyAdapter` (OFT/OpenVLA over ZMQ or websocket, openpi-style) |
| `planning/envs.py` | `EnvAdapter` protocol plus `PushTEnvAdapter` (current behavior), `LiberoEnvAdapter`, and later `LiberoPlusEnvAdapter` and `MetaWorldEnvAdapter` |
| `planning/rewards.py` | `RewardModel` protocol: `calibrated(latents, task_id)`. Implementations: `GlobalLatentReward` (wraps `LatentReward`), `PerTaskLatentReward` (R1), `ProgressHeadReward` (R2) |
| `reward/progress_head.py`, `reward/train_progress_head.py` | R2 model and training. Encodes `lerobot/libero_plus` frames and failure rollouts with the WM encoder, plus dreamed latents |
| `reward/goal_embedding.py` (changed) | Add a `per_task` mode grouping by `task_index` (today it uses all episodes, `goal_embedding.py:53-84`) |
| `models/predictor.py` (changed) | `dream(..., video_history=None)` and `encode_video_history()`. Remove the `NotImplementedError` at 448-451 when `video_history` is supplied |
| `scripts/refinement.py` (changed) | Per-dim `env_low/env_high` arrays; `refine_mask` (freeze gripper); `refine_best_of_n` accepts **policy candidates** `[N,T,A]` as well as Gaussian perturbations; `Dreamer.score` takes `task_id` and optional `video_history`; `dream_chained` |
| `scripts/closed_loop_eval.py` (changed) | Generic loop over (`EnvAdapter`, `PolicyAdapter`, `RewardModel`). Flags `--env {pusht,libero,libero_plus,metaworld} --policy {diffusion_pusht,pi05,pi0,smolvla,oft}` and conditions `baseline, random_of_n, consensus_of_n, wm_best_of_n, refine, hybrid, sim_oracle_of_n, guided`. Episode key = `(suite, task_id, init_state_id, seed)`. **Must reproduce PushT results bit for bit on 20 seeds** before merging |
| `scripts/closed_loop_gates_libero.py` | Gates G0 to G6 (section 4.6) |
| `scripts/analyze_closed_loop.py` (changed) | Pair by episode key; task-stratified tests; per-suite and per-perturbation tables |
| `slurm/closed_loop_eval_libero.sh` | `export MUJOCO_GL=egl`; array job sharded by `(suite, task_id)`; 3 or 4 workers per 96 GB GPU |
| `configs/libero.yaml` (optional change) | Variant config for a no-video retrain if G2 fails |

Packaging alternative: keep the adapters in `scripts/` next to `refinement.py` if a top-level `planning/` package is unwanted. The logic is the same.

### 4.2 `PolicyAdapter` sketch

```python
class PolicyAdapter(Protocol):
    chunk_len: int          # 50 for pi0/pi05/smolvla, 16 for diffusion_pusht, 8 for OFT
    n_exec: int             # actions executed per call (10 for pi05 lerobot)
    chunk_start: int        # 0 for VLAs, n_obs_steps-1 for DiffusionPolicy
    action_dim: int
    stochastic: bool        # False for OFT -> fall back to Gaussian perturbation

    def reset(self, task_text: str, episode_seed: int) -> None: ...
    def observe(self, raw_obs: dict) -> None: ...          # env_preprocessor + preprocessor, cached
    def sample_chunk(self, gen: torch.Generator) -> Tensor:  # [T, A] env units
    def sample_n(self, n: int, gen0: torch.Generator, gen_extra: torch.Generator) -> Tensor:
        """[n, T, A]; candidate 0 drawn from gen0 so it equals the baseline chunk."""
    def guided_chunk(self, guide_fn, gen, steps: tuple[int, ...]) -> Tensor: ...  # optional
```

**`LerobotFlowVLAAdapter` details**
- **Observation path:** `preprocess_observation` → `add_envs_task` → `env_preprocessor` → `preprocessor`, as in `data/libero/vla/episode_utils.py:37-47`.
- **Noise:** `noise = torch.randn(n, chunk, max_action_dim, generator=...)`. Call `policy.predict_action_chunk(batch_rep, noise=noise)`, or `policy.model.sample_actions(...)` directly if the 0.4.3 kwargs path does not forward `noise` [U, check].
- **Output:** postprocess (unnormalize) to env units. Bypass `select_action`'s internal queue so the adapter controls execution.

### 4.3 `LiberoEnvAdapter`

- **Construction:** build `lerobot.envs.libero.LiberoEnv` directly, with `episode_index=init_state_id`, `obs_type="pixels_agent_pos"`, `control_mode="relative"`, `num_steps_wait=0`.
  - Constructing directly controls the init state, which `make_env(n_envs=1)` pins to 0.
  - Then run the 10 settle steps with `[0]*6+[-1]`, pushing each frame into the `FrameBuffer`.
- **WM inputs:** `wm_frame(obs) = obs["pixels"]["image"][::-1, ::-1]`; `wm_state(obs)` uses the same 8-D construction as `LiberoProcessorStep`.
- **Success and auto-reset:** success comes from `info["is_success"]`. Break on `terminated` because of the auto-reset.
- **Progress:** fraction of BDDL goal predicates satisfied [U API].
- **Sim state:** `get_sim_state()` / `set_sim_state()` via robosuite `sim.get_state()` / `set_state()` [U exact API], for the `sim_oracle_of_n` diagnostic: execute each candidate's first 13 steps in a cloned sim, score the **real** future frames with the same reward, restore.
- **Episode identity:** `(suite, task_id, init_state_id, seed)`, with 50 init states per task.

### 4.4 Experiment matrix

**Conditions**
- C0 `baseline`
- C1 `random_of_n`: execute a uniformly random policy sample; controls for the "resampling" effect
- C2 `consensus_of_n`: execute the medoid chunk with no WM; controls for ensembling, RoboMonkey-like
- C3 `wm_best_of_n`: N=8 policy samples, WM + reward pick
- C4 `refine`: Algorithm 1, stagnation trigger
- C5 `hybrid`: C3 then C4
- D1 `sim_oracle_of_n`: diagnostic, same reward on real futures
- C6 `guided`: stretch goal

**Phases**

| Phase | Suite / setting | Policies | Conditions | Episodes per condition |
|---|---|---|---|---|
| A. Pilot and gates | LIBERO-10, 10 tasks x 10 init states | pi0.5 | C0, C1, C3, C4, D1 | 100 |
| B. Main vanilla | LIBERO-10, 10 tasks x 50 init states | pi0.5, and SmolVLA or pi0 | C0 to C5 | 500 |
| C. Robustness (headroom) | LIBERO-Plus: 4 suites x {light, background, noise, layout, language} x 20 variants, 1 episode each (follow the benchmark's one-episode-per-variant protocol [V docs]); camera and robot-init reported separately | pi0.5 (vanilla-LIBERO trained), plus `smolvla_libero_plus` as the matched-data control | C0, C1, C3, C4 (+ C5 if budget allows) | 400 |
| D. Ablations (on the B or C subset) | | pi0.5 | N ∈ {2,4,8,16}; dream chaining {1,2,3}; WM denoise steps {3,5,10}; reward {R1, R2}; trigger {always, stagnation}; gripper frozen vs free; policy flow steps {10, 2} | 100 to 200 |
| E. Secondary benchmark (optional) | Meta-World MT50 with a no-video WM | `lerobot/smolvla_metaworld` | C0, C1, C3, C4 | 50 tasks x 10 seeds |

**Primary pre-registered contrast:** C3 vs C1 on Phase C. This isolates the WM's contribution from the plain benefit of resampling. Secondary contrasts: C3 vs C0, C4 vs C0, C5 vs C0, and C3 vs C2.

### 4.5 Metrics and statistics

**Metrics**
- **Primary:** binary success.
- **Secondary:**
  - steps to success on jointly successful pairs (Wilcoxon signed-rank)
  - final BDDL predicate fraction
  - trigger and accept fractions; r_before / r_after (already logged, `closed_loop_eval.py:331-353`)
  - per-chunk latency
- **Mechanism metrics:**
  - Spearman correlation between WM-predicted reward and sim-oracle reward across the N candidates (from D1)
  - success AUROC of the reward on dreamed futures

**Paired tests**
- Exact McNemar on pooled pairs (existing, `analyze_closed_loop.py:36-43`).
- Stratification by task: Cochran-Mantel-Haenszel, or conditional logistic regression with task strata.
- 95% CI for Δ success via a cluster bootstrap (resample tasks, then init states).
- Holm correction over the 4 or 5 planned contrasts.

**Power (illustrative)**
- With n=500 pairs, baseline 85% and a true +5 pp, roughly 60 discordant pairs (about 42 vs 17) give p ≈ 0.001.
- At a 96% baseline with +2 pp, roughly 25 discordant pairs (15 vs 10) are not significant.
- This is the quantitative reason for H1 and H2.

**Determinism:** MuJoCo plus GPU nondeterminism can break bit-level pairing. The init state and policy noise stream are still shared, so the paired analysis stays valid. Log a hash of the executed actions per episode to measure how often C0 and "no accepted switch" runs actually coincide.

### 4.6 Gates (run before Phase B)

| Gate | Check | Pass criterion |
|---|---|---|
| G0 harness | Custom loop with pi0.5, C0 on LIBERO-10 (100 episodes) vs the published 92 to 96% and a `lerobot-eval` run | Within the Wilson CI |
| G1 frames | Env frame `[::-1, ::-1]` vs first frames of `lerobot/libero_plus` for the same task (visual check plus latent-mean distance); camera key `image` vs `front` | Same orientation and framing |
| G2 action sensitivity | `scripts/diag_action_conditioning.py` on the LIBERO checkpoint: action-swap divergence vs noise floor, and correct < shuffled/random error | Divergence clearly above the noise floor; otherwise retrain without video |
| G3 dream | Port `gate_dream` (`closed_loop_gates.py:118-166`) to 7-D/8-D with `video_history`; finite, non-zero action gradients; peak memory | Pass as on PushT |
| G4 env dream | Dream from live pi0.5 rollouts with executed actions; latent MSE / LPIPS vs real futures | Better than the copy-last-frame baseline |
| G5 reward validity | Reward on real frames vs predicate fraction / normalized time (Pearson); success AUROC on held-out success and failure rollouts | r > 0.5, AUROC > 0.75 (suggested thresholds) |
| G6 ranking | Spearman between WM-predicted and sim-oracle candidate rewards over N=8 pi0.5 samples | Clearly > 0. **If about 0, stop and fix the WM or reward before Phase B** |

### 4.7 Compute estimates [all U; replace with Phase A measurements]

**Per-call costs**
- Sim plus 2-camera 256² render: about 10 to 20 ms per step on CPU with EGL.
- pi0.5 chunk (10 flow steps, bf16): about 60 to 120 ms. A batch of 8 is about 1.5 to 2.5x that.
- WM dream, batch 8, 5 Euler steps (24-layer, 1024-wide DiT): about 0.1 to 0.3 s.
- Gradient refine with K=5 and checkpointing: about 1 to 2 s per triggered chunk.

**LIBERO-10 episode (about 300 steps on success, 520 on failure, about 30 to 52 chunks)**

| Condition | Time per episode | 500 episodes |
|---|---|---|
| C0 | about 8 to 15 s | about 1.5 to 2 GPU-h |
| C3 | about 25 to 40 s | about 4 to 6 GPU-h |
| C4 | about 20 to 60 s, depending on trigger rate | about 3 to 8 GPU-h |

**Totals**
- Phase B (2 policies x 6 conditions): about 50 to 70 GPU-h. Phase C: about 15 to 25 GPU-h. Phase D: about 20 GPU-h.
- Parallelism: about 3 or 4 workers per 96 GB GPU. pi0.5 about 8 GB plus the WM (VAE + VJEPA2-L + DiT) a few GB per worker; the CPU-bound sim dominates.
- One-offs:
  - no-video WM retrain if G2 fails: about 48 h on 1 GPU (`slurm/scripts/train/libero.sh:3`)
  - progress head: encode about 0.5 to 1M frames plus training, about 5 to 10 GPU-h
  - failure rollouts: reuse `slurm/scripts/libero_failure_dataset.sh` (8 h A100), fixing the init-state diversity bug

### 4.8 Suggested order of work

1. Load `lerobot/pi05_libero_finetuned` under lerobot 0.4.3. Write `LiberoEnvAdapter` and `LerobotFlowVLAAdapter`. Run G0 and G1.
2. Run G2 on the existing LIBERO checkpoint. Extend `dream()` with `video_history`, or start the no-video retrain in parallel.
3. Build per-task R1 embeddings and start R2 data collection (pi0.5 and SmolVLA rollouts, success and failure, many init states). Run G5.
4. Implement C1, C3 and D1. Run Phase A and G6. Decide go or no-go on the reward and WM.
5. Refactor `closed_loop_eval.py` behind adapters; check PushT reproduction.
6. Run Phase B and the LIBERO-Plus env setup (separate env), then Phase C and the ablations.
7. Stretch goals: guided denoising (C6), the OFT remote adapter, Meta-World.

### 4.9 Risks and mitigations

1. **The WM ignores actions or cannot rank candidates.** There is precedent on Meta-World. Mitigation: G2 and G6 early; no-video retrain; add failure and perturbed-action data (`configs/libero.yaml:26-33`), so the WM sees off-demo actions. Today it trained on demonstrations only, so dreams of bad actions may be optimistic.
2. **Reward quality and reward hacking under best-of-N.** Prior work shows larger N hurts with an inaccurate verifier [V, arXiv 2611.33398]. Mitigation: R2 trained on dreamed latents, `accept_margin` calibrated on the reward's holdout error (as on PushT, `closed_loop_eval.py:372-374`), N sweep, the C1/C2 controls, and the D1 oracle.
3. **Short lookahead (0.6 s) vs long tasks.** Mitigation: chained dreams, a progress-shaped reward, and a stagnation trigger targeted at stuck states (`refinement.py:120-139`).
4. **Ceiling effects.** Mitigation: H1 to H4 and a pre-registered primary contrast on Phase C.
5. **Software drift:**
   - lerobot 0.4.3 vs `_v044` checkpoints, and main moved envs to `lerobot.sim.integrations`.
   - LIBERO-Plus replaces `libero` and needs main-only init-state logic.
   - Mitigation: separate conda envs per benchmark; pin hub revisions; port the 40-line init-state function.
6. **Observation mismatches** (flip, camera key `image` vs `front`, 256 → 224 resize, axis-angle sign wrap in state dims 3 to 5). Mitigation: G1, plus logging normalized state ranges against `libero_plus` min/max.
7. **Gripper and rotation refinement destabilizing grasps.** Mitigation: freeze dim 6 by default; ablate.
8. **Overlap with very recent prior work** on WM-based selection among sampled VLA chunks (DreamSteer, arXiv 2607.02865; DREAM-Chunk, 2606.18589; FOREWARN, 2502.01828; test-time scaling for world action models, 2607.17454; VLAPS, 2508.12211). Mitigation: position the contribution as (i) **gradient** refinement through a differentiable latent dream with trigger and trust region, (ii) one WM serving several VLAs through an adapter, (iii) refinement under WM-in-distribution / policy-OOD shift (LIBERO-Plus), and (iv) the oracle decomposition (WM error vs reward error). Read these papers before writing the related-work section; they were found by title and abstract only.
9. **Data-generation bug.** `n_envs=1` in `data/libero/vla` pins init state 0, which limits diversity in `libero_failures_lerobot`. Mitigation: construct `LiberoEnv(episode_index=i)` per episode.

---

## 5. Items not verified

- Whether lerobot 0.4.3 loads the `_v044` checkpoints, and whether `predict_action_chunk(noise=...)` forwards `noise` in 0.4.3. `sample_actions` takes it either way.
- Orientation of `lerobot/libero_plus` frames (expected upright), and whether it filters no-op actions.
- pi0.5 numbers on LIBERO-Plus; lerobot checkpoint success rates for pi0, SmolVLA and pi0-FAST on vanilla LIBERO.
- All latency and memory estimates in 4.7; OSC metric scaling of the trust region.
- The BDDL predicate API and robosuite sim-state clone API names.
- The impact of the 0.4.3 fixed-init-state behavior on lerobot's published 97.5%.

## 6. Sources

- lerobot LIBERO docs (v0.4.3 and main): https://huggingface.co/docs/lerobot/libero ; https://github.com/huggingface/lerobot/blob/v0.4.3/docs/source/libero.mdx
- lerobot LIBERO-Plus docs: https://github.com/huggingface/lerobot/blob/main/docs/source/libero_plus.mdx
- lerobot code: v0.4.3 `src/lerobot/envs/libero.py`, `src/lerobot/processor/env_processor.py`, `src/lerobot/policies/pi05/modeling_pi05.py`; main `src/lerobot/sim/integrations/libero.py`
- Dataset metadata: https://huggingface.co/datasets/lerobot/libero_plus (meta/info.json, meta/stats.json)
- Checkpoints: https://huggingface.co/lerobot/pi05_libero_finetuned_v044 , https://huggingface.co/lerobot/pi0_libero_finetuned_v044 , https://huggingface.co/lerobot/smolvla_libero , https://huggingface.co/lerobot/smolvla_libero_plus , https://huggingface.co/lerobot/smolvla_metaworld , https://huggingface.co/lerobot/xvla-libero
- openpi: https://github.com/Physical-Intelligence/openpi (examples/libero)
- OpenVLA: https://github.com/openvla/openvla ; OpenVLA-OFT: arXiv 2502.19645, https://github.com/moojink/openvla-oft/blob/main/LIBERO.md
- SmolVLA: arXiv 2506.01844
- LIBERO-Plus: arXiv 2510.13626, https://github.com/sylvestf/LIBERO-plus ; LIBERO-PRO: arXiv 2510.03827
- Test-time steering and selection: RoboMonkey 2506.17811; V-GPS 2410.13816; FOREWARN 2502.01828; MG-Select 2510.05681; VLAPS 2508.12211; Verify-Act-Distill 2610.14885; best-of-N reward hacking 2611.33398; TTS for world action models 2607.17454; DreamSteer 2607.02865; DREAM-Chunk 2606.18589
