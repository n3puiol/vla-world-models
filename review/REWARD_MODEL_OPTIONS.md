# Reward model options for the dream-and-refine loop

Date: 2026-12-14. Scope: can the goal-embedding reward (`reward/latent_reward.py`, `reward/goal_embedding.py`, `scripts/recalibrate_reward_env.py`) be replaced by a pretrained or general reward / progress model, and how should any replacement be validated.

Evidence tags used below:

- **[V]** verified in this session by reading the linked page, paper HTML, model card, or source file.
- **[M]** stated from memory of the paper; not re-read in this session. Check before citing in the thesis.
- **[U]** could not be verified, or is an estimate.

Nothing was executed on a GPU. No weights were downloaded. All latency and memory numbers are either quoted from papers or marked as estimates.

---

## 1. Short answer

1. A pretrained video-language reward model can replace the current reward **for best-of-N selection on decoded dreams**, and one candidate is a close fit: **Robometer-4B**. It is language-conditioned, outputs dense progress and success probability, was trained on LIBERO expert data plus LIBERO failure trajectories, and its own paper already uses it to rank 6 world-model-generated futures and execute the best chunk (Appendix G, proof of concept, one task, 10 trials) [V].
2. No pretrained model in the list can serve as the reward **for gradient refinement**. All of the strong ones are 4B to 8B VLMs fed through a non-differentiable image processor, cost roughly a second per call, and would be trivially exploitable by pixel-level gradients. Gradient refinement needs a small differentiable head on world-model latents.
3. The sensible design is therefore a **hybrid**: a small, task-conditioned, spatial head on WM latents (the R2 option already in `review/VLA_CLOSED_LOOP_PLAN.md`) that is trained on simulator ground truth and, where ground truth is not dense, on labels from a pretrained teacher (Robometer). The teacher also acts as an independent pixel-space judge for best-of-N and as a cross-check on the head.
4. For PushT a pretrained model is not needed and is unlikely to work zero-shot (2D top-down sim, no robot, not in any training set that could be verified). Simulator coverage is free ground truth, so the right PushT reward is a spatial latent regressor on coverage, validated by branching.
5. The largest risk is not which model is picked but **temporal resolution**: the dream window is 12 env steps (5 frames, about 0.6 s on LIBERO at 20 Hz, 1.2 s on PushT at 10 Hz). Candidate chunks from one state differ by a small fraction of total task progress. Whether any reward, pretrained or learned, ranks such candidates correctly is an empirical question. Section 6 gives a protocol whose first gate tests this on real simulator futures before any world model is involved.

---

## 2. What the loop needs, and what the repo can provide

Facts read from the code in this worktree:

| Item | Finding | Where |
|---|---|---|
| Dream output | `Predictor.dream()` returns latents `[B, h, N, C]` with `h = horizon // horizon_skip = 5` frames spaced 3 env steps apart; differentiable with respect to actions; 5 Euler steps in the loop | `models/predictor.py:415-498`, `scripts/refinement.py:182-222` |
| Current reward input | spatial mean over the `N` tokens of the last dream frame only (`reward_frames = 1`) | `reward/latent_reward.py:53`, `scripts/refinement.py:221` |
| Decoding, CNN encoder (PushT closed loop) | `CNNEncoder.decode()` exists and keeps gradients; 14x14x8 latents at 224 px | `models/encoder.py:65-177` |
| Decoding, SD-VAE encoder (`stabilityai/sd-vae-ft-mse`, default and LIBERO configs) | `VAEEncoder.decode()` exists but is wrapped in `torch.no_grad()`; 28x28x4 latents at 224 px. Fine for best-of-N. Gradient use needs a grad-enabled variant | `models/encoder.py:13-62`, `configs/model/default.yaml`, `configs/libero.yaml` |
| Decoding, feature encoders (DINOv3, V-JEPA2, X-VLA, SmolVLA, PI05 SigLIP) | no decoder. Any pixel-space reward is impossible with these world models; only latent heads work | `models/encoder.py:180-546` |
| Language in the WM | none. The task must enter through the reward | `review/VLA_CLOSED_LOOP_PLAN.md` section 2.3 |
| Pinned lerobot | `0.4.3`, editable path `./lerobot`, checkout not present locally | `uv.lock:1108-1110`, `pyproject.toml:38` |
| Pinned stack | `transformers 4.57.3`, `torch 2.7.1`, `diffusers 0.35.2`, `requires-python >= 3.11` | `uv.lock` |

Requirements derived from the reviews (`review/REPO_REVIEW.md` findings 3 and 2.1, `review/VLA_CLOSED_LOOP_PLAN.md` section 2.6):

- **R-rank**: rank candidate chunks from the *same state*. Pooled correlation with progress over an episode is not sufficient.
- **R-dream**: do so on dreamed (smoothed, mean-regressed) futures, not only on real frames.
- **R-lang**: express 40 language-conditioned LIBERO tasks.
- **R-grad** (only for gradient refinement): differentiable with respect to the dreamed latents, cheap enough for K = 5 backward passes per chunk, and hard to exploit.
- **R-cost** (best-of-N): N in 8..32 candidates per decision, about 30 to 65 decisions per LIBERO episode (220 to 520 steps, 8 executed per chunk).

---

## 3. The lerobot reward models

### 3.1 Which lerobot version has them

Checked against the GitHub tags of `huggingface/lerobot` (directory listings via the GitHub API) [V]:

| Version (release date) | Reward code |
|---|---|
| v0.4.3 (2026-01-22), **pinned here** | No `lerobot/rewards/`. SARM exists as `lerobot/policies/sarm/` (trainable, with `[sarm]` extra). No Robometer, no TOPReward |
| v0.4.4, v0.5.0, v0.5.1 | Same: SARM under `policies/sarm`, no `rewards/` package |
| **v0.6.0 (2026-07-06)** | First tag with `src/lerobot/rewards/` containing `classifier`, `sarm`, `robometer`, `topreward`, `factory.py`, `pretrained.py`. Extras `[robometer]`, `[topreward]`, `[sarm]` |
| v0.6.1, v0.7.0 | Same layout |
| v0.7.1 (2026-12-10) | Adds `rewards/scoring.py` and `rewards/prediction.py`. The `lerobot-score` CLI and `scores/<name>.parquet` store described in the docs match this layout. Whether `lerobot-score` existed in another location in v0.7.0 was not checked [U] |

Dependency gap [V from the `pyproject.toml` of each tag]:

- v0.4.3: `python >= 3.10`, `torch < 2.8`, `transformers >= 4.57.1, < 5`.
- v0.6.0: `python >= 3.12`, `torch >= 2.7`, `transformers >= 5.4, < 5.6`.
- v0.7.1: `python >= 3.12`, `transformers >= 5.22, < 5.23`.

Consequence: Robometer and TOPReward cannot be imported from the pinned lerobot 0.4.3. Upgrading lerobot in place means a transformers major-version jump and a Python bump, which puts the pi0.5 policy path and the "reproduce PushT bit for bit" requirement of the plan at risk. The low-risk route is a **second, separate environment** (lerobot >= 0.7.1 with `--extra robometer`) used only for teacher labelling and, optionally, as a scoring server process. An alternative is the upstream repository `github.com/robometer/robometer`; whether it runs on `transformers 4.57.3` was not checked [U].

Docs read: [reward_scoring](https://huggingface.co/docs/lerobot/en/reward_scoring), [sarm](https://huggingface.co/docs/lerobot/en/sarm), [robometer](https://huggingface.co/docs/lerobot/en/robometer), [topreward](https://huggingface.co/docs/lerobot/en/topreward) [V].

### 3.2 `lerobot-score` (offline scoring)

- Runs a reward model over a `LeRobotDataset` and writes frame-aligned signals to `scores/<name>.parquet`, joined on `(episode_index, frame_index)` [V].
- Signals: `robometer.progress`, `robometer.success_probability`, `topreward.progress`, `sarm.sparse_progress`, `sarm.dense_progress`, plus SARM stage indices [V].
- The docs state the scope explicitly: offline annotation, inspection, filtering and relabelling, "outside the environment control loop" [V]. It is not an online reward API.
- Fit for this repo: it is exactly the tool for **teacher labelling** of `lerobot/libero_plus`, `n3puiol/libero_failures_lerobot` and Phase A rollouts (once those are stored as LeRobot datasets). The docs use `lerobot/libero_10_image` with `lerobot/Robometer-4B` as their own example [V].
- Caveat: the Robometer frame scorer predicts each frame from 4 frames spread over the prefix ending at it (`num_subsampled_frames = 4`) [V]. TOPReward's dataset signal is min-max normalized per episode and interpolated between 15 scored prefixes [V], which is non-causal and unsuitable as an absolute label.

### 3.3 Robometer

Sources: [docs](https://huggingface.co/docs/lerobot/en/robometer), [paper arXiv 2603.02115](https://arxiv.org/abs/2603.02115) (RSS 2026, full HTML read in three parts), [model card](https://huggingface.co/lerobot/Robometer-4B), lerobot v0.7.1 source `rewards/robometer/modeling_robometer.py` and `processor_robometer.py`.

- **Model**: Qwen3-VL-4B-Instruct backbone plus three small heads: progress (10 discrete bins, converted to a continuous value by softmax expectation), success (sigmoid), preference (pairwise, used in training). 4B parameters, BF16, Apache-2.0 [V].
- **Input**: a frame sequence plus a task string. `max_frames = 8`. Training subsamples T = 8 frames from a prefix, always including the first and the current frame; data stored with the shortest image edge resized to 240 px [V].
- **Output**: per-frame progress in [0, 1] and per-frame success probability, shape `(batch, num_frames)` [V].
- **lerobot integration**: inference only. The preference head is loaded but not exposed [V].
- **Training data (RBM-1M)**: about 1M trajectories, 21 embodiments; expert robot data, human video, simulation and failure data. Relevant rows of the dataset table: **LIBERO 1,709 expert trajectories from LIBERO-10/Object/Spatial/Goal; 1,473 LIBERO failure trajectories made by adding Gaussian noise to demonstration actions; Meta-World 100 expert trajectories (20 tasks, 5 demos each), no Meta-World failures listed**. PushT is not mentioned [V].
- **Reported quality**: VOC Pearson 0.94 on its real-world OOD set and 0.92 in-distribution; Kendall tau-a 0.64 (table) on OOD. Ablation on LIBERO-90: Kendall tau 0.63 progress-only, 0.74 with the preference loss, 0.92 with failure data. Preference accuracy 82.5 percent on different-quality pairs [V].
- **World-model use in the paper (Appendix G)**: DreamZero generates 6 candidate observation sequences per step; Robometer progress ranks them; the action chunk of the top-ranked one is executed. Chunk length 24, about 1.6 s of generated video. Success 20 to 70 percent on one real task, 10 trials, described by the authors as a proof of concept. Robometer forward pass about 0.6 to 1 s on an H200 [V]. This is the same pattern as this repo's `wm_best_of_n`, with three differences that matter: a much stronger video world model, a 1.6 s instead of 0.6 s window, and no gradient refinement.
- **Stated limitations**: subsampled input loses fine temporal detail; rare failure modes under-covered; no access to forces or contact [V].
- **LIBERO-specific checkpoints on the Hub**: `aliangdw/Robometer-4B-LIBERO`, `aliangdw/Robometer-4B-LIBERO-No-Fail`, `aliangdw/Robometer-4B-LIBERO-Prog-Only`, `jesbu1/robometer-4b-fft-libero`, `jesbu1/robometer-4b-lora-libero2k` exist in the Hub listing [V]. Their contents, provenance and compatibility with the lerobot loader were not checked [U]. They look like the paper's LIBERO ablation models.

Assessment against the six criteria:

1. *Input space*: pixels. Requires `decode()`. Works with the CNN and SD-VAE world models; impossible with a PI05/SigLIP or DINO world model. Needs an episode-level prefix: first frame, a few real history frames, then dreamed frames. The 5 dreamed frames fit in the 8-frame budget (for example first frame + 2 real + 5 dreamed).
2. *Differentiability*: not in practice. The processor converts frames to uint8 PIL images (`processor_robometer.py:66-87`) [V]. Bypassing it with a differentiable resize and patchify is conceivable, but backprop through a 4B VLM, a decoder and 5 DiT Euler steps for K = 5 steps is expensive, and pixel gradients through a VLM are the classic recipe for adversarial inputs. Best-of-N only. Cost: about 0.6 to 1 s per forward [V, paper]; batched N = 8 probably a few seconds per decision, so roughly 1 to 5 minutes of reward time per LIBERO episode [U, estimate]. About 9 GB of weights in BF16 [U, estimate from 4B params].
3. *Task conditioning*: language. No goal image, no demos.
4. *Domain fit*: LIBERO in distribution (expert and noise-failure data, agentview assumed). LIBERO-Plus perturbations (camera, lighting, background, layout, language) are partly out of distribution, which is a legitimate thesis variable. Meta-World weakly covered. PushT out of distribution. Image orientation (the 180 degree flip issue) must match whatever the LIBERO training data used; test both orientations on real frames [U]. Robustness to blurry dreams: only the single DreamZero experiment as evidence.
5. *Signal*: dense progress and success probability. Progress is trained with a trajectory-preference loss, which is the closest of all candidates to the ranking property the loop needs, but the preference pairs are whole trajectories of different quality, not 0.6 s branches from one state.
6. *Integration*: separate environment or server process (section 3.1); new pixel-judge reward class; `Dreamer` must pass decoded frames, task string and a real-frame prefix.

### 3.4 TOPReward

Sources: [docs](https://huggingface.co/docs/lerobot/en/topreward), [paper arXiv 2602.19313](https://arxiv.org/abs/2602.19313) (full HTML read), lerobot v0.7.1 source.

- **Method**: zero-shot. A frozen VLM (default `Qwen/Qwen3-VL-8B-Instruct`, about 16 GB download) is prompted with the video and "... completes the following task: <instruction> ... The answer is: True"; the reward is the log-probability of the final "True" token. One scalar per video prefix [V].
- **Reported quality**: VOC 0.874 (Qwen3-VL-8B) on 33 filtered Open X datasets and 0.942 on ManiRewardBench, versus GVL 0.218 and 0.316 with the same VLM; success detection ROC-AUC 0.939 [V]. No simulation benchmark is evaluated in the paper [V].
- **Conflicting evidence**: the Robometer paper reports TOPReward at VOC 0.40 to 0.42 and Kendall 0.13 on its benchmarks, while the TOPReward paper reports itself slightly above Robometer-4B on its own benchmarks [V both]. Each paper wins on its own data. Treat neither number as transferable to LIBERO.
- **Limitations stated**: fine-grained spatial reasoning and small objects give noisy estimates; sensitive to chat template and answer token; per-episode min-max normalization is non-causal and for visualization only [V]. The lerobot port's preprocessing differs from upstream, so numbers are not comparable to the paper [V].

Assessment:

1. *Input*: pixels, up to 16 frames, language. Same decode requirement as Robometer.
2. *Differentiability*: none in practice; 8B VLM, one forward per candidate. Roughly twice the cost of Robometer per call [U].
3. *Conditioning*: language.
4. *Domain fit*: no sim evidence at all. Zero-shot, so no LIBERO training advantage. On PushT, a generic VLM may answer "is the T on the target" at the coarse level, but 2D fine alignment is precisely the stated weak spot [U].
5. *Signal*: raw log-probability of "task completed". For within-state ranking the raw value can be compared across candidates directly (the per-episode normalization is not needed). Whether log-prob differences between two 0.6 s branches are meaningful is not analysed in the paper [V that it is absent].
6. *Integration*: same as Robometer (needs lerobot >= 0.6.0 or a standalone few-line implementation with `transformers`; Qwen3-VL class availability in `transformers 4.57.3` not checked [U]).

Use: a second, independent zero-shot judge for an ablation ("trained reward model vs zero-shot VLM"). Not a first choice.

### 3.5 SARM

Sources: [docs](https://huggingface.co/docs/lerobot/en/sarm), [paper arXiv 2509.25358](https://arxiv.org/abs/2509.25358) (abstract), lerobot source at v0.4.3 and v0.7.1.

- **Not a pretrained general model.** It is trained per dataset. A Hub search for lerobot SARM checkpoints returned nothing [V for the search; absence is not proof].
- **Architecture**: frozen CLIP ViT-B/32 image and text features (512-d) plus robot state, fed to stage and subtask transformers (`hidden_dim 768`, 8 layers, 12 heads); targets `stage + tau` [V].
- **Temporal context**: `n_obs_steps = 8` history frames at `frame_gap = 30` frames, about 8 s of context at 30 fps, plus rewind augmentation [V]. This is far longer than the dream window and assumes a long real history.
- **Labels**: `single_stage` mode needs no annotation and is linear time progress 0 to 1; `dense_only` and `dual` need subtask annotations produced by a VLM (default `Qwen/Qwen3-VL-30B-A3B-Instruct`) [V].
- **Training data**: demonstrations with rewind augmentation. No real failure data in the default recipe [V from docs].
- **Present in the pinned lerobot 0.4.3** as `lerobot.policies.sarm` [V]. It is the only one of the three usable without an upgrade.

Assessment:

1. *Input*: CLIP features of pixels plus joint state. Cannot consume WM latents without replacing its encoder; at that point it is simply "a transformer head on latents", which is option R2.
2. *Differentiability*: the head is small and differentiable; the lerobot pipeline computes CLIP features without gradients. A custom path (decode, resize, CLIP ViT-B/32, head) would be differentiable and cheap (about 150M parameters [M]), but nothing in SARM was designed for it.
3. *Conditioning*: language via CLIP text features. Multi-task training on 40 LIBERO tasks is plausible but untested [U].
4. *Domain fit*: whatever it is trained on. Meant for long-horizon, multi-stage real tasks (T-shirt folding) [V].
5. *Signal*: stage-aware dense progress. In `single_stage` mode the target is identical to `t/T`, the same target the plan's R2 uses.
6. *Integration*: training run on `lerobot/libero_plus`; the 8 s context and state input do not match the dream interface.

Use: borrow two ideas (stage-aware progress targets that are consistent across demos of different length; rewind augmentation as synthetic "regress" data) for the latent head. Do not adopt the model itself.

---

## 4. Other candidates

Details in this section are **[M]** unless tagged otherwise.

| Candidate | What it is | Verdict for this repo |
|---|---|---|
| **GVL** ([2411.04549](https://arxiv.org/abs/2411.04549)) | In-context value estimation by asking a VLM to order shuffled frames; zero-shot [V abstract]. Strong results depend on Gemini-class API models; with open Qwen3-VL-8B both the TOPReward and Robometer papers report low VOC (0.2 to 0.3) [V] | API cost and latency per decision, not differentiable, weak with local models. Skip |
| **VIP** ([2210.00030](https://arxiv.org/abs/2210.00030)) | ResNet-50 embedding trained on Ego4D; value = negative embedding distance to a **goal image** | Small and differentiable, but needs a goal image per task and init state. Same failure mode as the current reward (appearance distance). Skip, or use as a cheap baseline R3 variant |
| **LIV** ([2306.00958](https://arxiv.org/abs/2306.00958)) | CLIP-ResNet-50 based language-image value; goal can be text; intended to be fine-tuned on in-domain demos | Small, differentiable, language-conditioned, single-frame. Zero-shot quality on sim is known to be weak; needs in-domain fine-tuning, after which it is equivalent to a learned head with a pixel encoder. Reasonable differentiable pixel-space baseline if a pixel reward is wanted for the gradient path |
| **Rank2Reward** ([2404.14735](https://arxiv.org/abs/2404.14735)) | Per-task temporal ranking of demo frames plus a discriminator against policy data | Per-task training, no language. The *ranking loss* is worth copying into the head |
| **RoboCLIP** ([2310.07899](https://arxiv.org/abs/2310.07899)) | S3D video-text similarity as a sparse episode-end reward | Sparse, needs long clips, weak discrimination. Skip |
| **ReWiND** ([2505.10911](https://arxiv.org/abs/2505.10911)) | Language-conditioned reward from a small demo set; abstract verified [V]. Architecture [M]: frozen DINOv2 frame features and frozen sentence embeddings into a small cross-modal transformer predicting progress, with video-rewind augmentation; evaluated on Meta-World | The best **architectural template** for the latent head: frozen visual tokens + frozen text embedding + small transformer + rewind negatives. Robometer reports it at VOC 0.46 to 0.51 zero-shot on its benchmarks [V], so use the recipe, not the weights |
| **PROGRESSOR** ([2411.17764](https://arxiv.org/abs/2411.17764)) | Self-supervised progress distribution from (initial, current, goal) frames | Needs a goal frame. Skip |
| **Video-Language Critic** ([2405.19988](https://arxiv.org/abs/2405.19988)) | Contrastive plus temporal-ranking video-language reward trained on Open X, tested on Meta-World | Older and weaker than Robometer. Skip |
| **VLAC** ([2509.15937](https://arxiv.org/abs/2509.15937)) | InternVL-based actor-critic; critic takes **two images plus a language goal and outputs a signed progress delta**; license cc-by-nc-sa-4.0 [V via search summary] | The pairwise-delta interface matches the loop well (compare current real frame with last dreamed frame, or two candidates' final frames). Robometer's paper reports it at VOC 0.16 to 0.17 on its benchmarks [V]. Possible second judge; lower priority |
| **RoboReward** ([2601.00675](https://arxiv.org/abs/2601.00675)) | Qwen3-VL 4B/8B reward models trained on Open X and RoboArena with human-verified labels; discrete end-of-episode score 1..5 [V via search summary] | Episode-level, coarse. Wrong granularity for a 12-step window. Skip |
| **RoboDopamine** | Appears as a baseline in the Robometer table (VOC 0.79 to 0.80) [V]; nothing else checked [U] | Not assessed |
| **Success detectors / lerobot `classifier`** | Binary image classifier reward (HIL-SERL style); `rewards/classifier` from v0.6.0, earlier under the SAC policy code [V directory listing] | Needs per-task training; binary success saturates at 0 for most of an episode, so it cannot rank mid-episode candidates. Useful only as an auxiliary head and for episode-end AUROC |
| **pi\*0.6 / RECAP** ([2511.14759](https://arxiv.org/abs/2511.14759)) | Advantage-conditioned VLA trained with RL [V abstract]. Details [M]: a language-conditioned distributional value function predicts (negative) steps to task completion, trained on demos and autonomous rollouts including failures; advantage is an n-step value difference. Value-function weights: no release known [U] | Not available as a model, but the **target definition is the right one** for this loop: value = expected normalized steps-to-success with failures mapped to the floor, advantage = V(dreamed end) - V(now). Adopt as the label recipe for the latent head |
| **FOREWARN** ([2502.01828](https://arxiv.org/abs/2502.01828)) | Latent world model predicts outcomes of candidate plans; a VLM is **aligned to the predicted latents** and filters the plans [V abstract] | Direct prior art for "VLM consumes WM latents, best-of-N". Already cited in the plan. Too heavy to reproduce; cite as related work |
| **Simulator oracle** | True reward on real branched futures | Not a deployable reward. It is the reference in every validation step below and the D1 diagnostic in the plan |
| **Learned head on WM latents (plan R2)** | Small attention-pooled, task-conditioned head on `[N, C]` latent tokens | The only option that satisfies R-grad. Recommended, with the changes in section 7 |

One additional reference that bears directly on the design: [arXiv 2611.33398](https://arxiv.org/abs/2611.33398) shows on LIBERO with pi0.5 that with an inaccurate verifier, increasing N in best-of-N selects candidates that exploit verifier error, and that verifier calibration and softmax selection mitigate this in some settings [V abstract]. Any reward chosen here must therefore be reported with an N sweep.

---

## 5. Comparison table

Legend: BoN = best-of-N. "Decode" = needs dreamed latents decoded to RGB.

| Option | Input | Temporal context | Differentiable for refinement | Size / cost per call | Task conditioning | Trained or tested on PushT / LIBERO / Meta-World | Signal | Fit for within-state ranking | Integration effort |
|---|---|---|---|---|---|---|---|---|---|
| Current `LatentReward` | WM latent, spatial mean | last dream frame | Yes | negligible | none (one goal/baseline pair) | calibrated on PushT env frames | goal-projection similarity | Unvalidated; gameable (review 2.1) | exists |
| **Robometer-4B** | Decode, RGB + text | up to 8 frames incl. first frame | No (practically) | 4B; 0.6 to 1 s [V paper] | language | LIBERO expert + noise failures, Meta-World 100 expert [V]; PushT no | progress 0..1 + success prob | Best available prior; trained with preference loss on trajectories; short-branch ranking untested | Medium: second env or server, decode, prefix handling |
| TOPReward (Qwen3-VL-8B) | Decode, RGB + text | up to 16 frames | No | 8B; about 2x Robometer [U] | language | none in sim [V] | log P("True") | Untested; noisy on fine spatial detail [V] | Medium, same as Robometer |
| SARM | CLIP features of RGB + state + text | 9 frames spanning about 8 s | Head yes, pipeline no | about 150M CLIP + small transformer [M] | language (CLIP text) | must be trained; no checkpoint found | stage-aware progress | Trained on demos only; long context mismatch | High: training + interface mismatch; available in lerobot 0.4.3 |
| GVL | Decode, RGB + text, API VLM | many shuffled frames | No | API call per decision | language | no | ordering-derived progress | Poor with local VLMs [V] | Low code, high cost |
| LIV / VIP | Decode, RGB (+ text or goal image) | single frame | Yes | ResNet-50 [M] | text (LIV) / goal image (VIP) | not zero-shot useful; fine-tune needed [M] | embedding-distance value | Similar weaknesses to current reward unless fine-tuned | Medium |
| VLAC critic | Decode, 2 RGB frames + text | pair | No | InternVL, size not checked [U] | language | not checked [U] | signed progress delta | Interface fits; reported weak on Robometer benchmarks [V] | Medium; non-commercial license |
| RoboReward | Decode, video + text | full episode | No | 4B / 8B | language | real only [V] | episode score 1..5 | Too coarse | n/a |
| RECAP-style value | n/a (not released [U]) | n/a | n/a | n/a | language | n/a | steps-to-success value, advantage | Right signal type | Use as label recipe |
| **Latent head, sim-supervised (R2+)** | WM latent tokens `[h, N, C]` + task embedding | 1 to 5 dream frames (+ current latent) | **Yes** | 1 to 5M params, sub-ms | task id or frozen text embedding | trained in-domain on real + dreamed latents | value / progress / success / pairwise rank | Can be trained directly on the ranking objective with branched data | Medium: new head, training script, data collection |
| **Latent head distilled from Robometer** | same | same | **Yes** | same | same | inherits teacher bias; in-domain student | teacher progress + success | Only as good as teacher on short branches; test first | Medium + teacher labelling |
| PushT coverage regressor | CNN latent grid `[14x14x8]` | last 1 to 2 dream frames | Yes | under 1M params | none needed | PushT sim ground truth | predicted coverage | Trainable on branched off-policy states | Low |

---

## 6. Validation protocol

The protocol applies to any reward `R` (pixel judge or latent head). It is ordered so that cheap gates fail early, and it separates reward error from world-model error. Thresholds are suggestions.

### Gate T0. Reward on real frames, episode level (cheap sanity)

- Data: held-out real episodes, successes and failures, for each task.
- Metrics: per-episode VOC (Spearman of `R` with time on successful episodes), success AUROC on final frames (success vs failure), pooled correlation with dense ground truth (PushT coverage; LIBERO fraction of BDDL goal predicates satisfied, API still [U] per the plan).
- Controls: wrong instruction (reward must drop), image flipped 180 degrees (find the orientation the model expects), static video (reward must not rise).
- Pass: AUROC > 0.75, mismatched-instruction reward clearly below matched. This gate only shows the reward is not broken; it does not validate ranking.

### Gate T1. Within-state ranking on **real** branched futures (the decisive gate for the reward alone)

- Sample `S` anchor states (suggest 200 on PushT, 10 per task on LIBERO for a first pass), stratified by episode phase, and including states from failed baseline rollouts.
- At each anchor, build `N = 16` candidate chunks: the policy's default chunk, further policy samples (different noise), Gaussian knot perturbations as in `refine_best_of_n`, and 2 deliberately bad chunks (zero action / reversed). Mixed sources matter: policy samples test on-manifold ranking, perturbations test the gradient neighbourhood.
- Execute each candidate in the simulator from the cloned state for the 12-step window (PushT: deterministic replay of `reset(seed)` + prefix, as review 2.1 describes; LIBERO: robosuite `sim.get_state()/set_state()`, exact API [U]).
- Ground truth per candidate:
  - `G_short`: dense ground truth at t+8 and t+12 (coverage; predicate fraction or a shaped distance for LIBERO).
  - `G_out`: outcome after continuing with the *baseline policy* from the branched state to episode end, averaged over `M = 3` policy seeds (success, final progress, steps to success). This is a Monte Carlo Q-value and is the quantity the loop actually wants to improve.
- Score the **real** future frames with `R`.
- Metrics, all computed within state and then averaged over states with a bootstrap CI over states:
  - Spearman and Kendall tau between `R` and `G_short`, and between `R` and `G_out`.
  - Pairwise ordering accuracy as a function of the ground-truth gap (ranking is only expected above some gap; this curve gives the reward's resolution and a principled `accept_margin`).
  - Top-1 regret: `G(best by truth) - G(argmax R)`, compared with regret of the default chunk and of a random candidate.
  - Fraction of states where `argmax R` beats the default chunk in truth.
- Also report the ceiling: Spearman between `G_short` and `G_out`. If a 12-step outcome barely predicts the episode outcome, no short-window reward can help and the lookahead must be extended (chained dreams) before anything else.
- Pass: mean within-state Spearman with `G_out` above about 0.2 with CI excluding 0, and top-1 selection significantly better than random-of-N. If the pretrained teacher fails here on real frames, it cannot work on dreams and should not be distilled as a ranking signal.

### Gate T2. Same candidates, **dreamed** futures (adds WM error)

- For the same anchors and candidates, dream with the exact closed-loop configuration (5 Euler steps, same weights, same preprocessing) and score dreamed futures with `R`.
- Metrics: the T1 metrics with `R(dream)`, plus
  - Spearman between `R(dream)` and `R(real)` across candidates (plan gate G6),
  - the 2x2 table {dynamics: simulator, WM} x {reward: ground truth, `R`}, which attributes lost ranking quality to the WM or to the reward,
  - domain-shift check: `R(real frame)`, `R(decode(encode(real frame)))`, `R(dream frame at same time)`; a systematic offset invalidates any comparison between a real-frame reward and a dream reward (review 1.5).
- Use several noise seeds per candidate and report how much of the between-candidate variance in `R(dream)` is noise variance. If noise variance dominates, average over noise samples or reduce N.

### Gate T3. Predicted versus realized improvement (selection and refinement)

- For every selection or accepted refinement at the anchors, execute both the default and the chosen or refined chunk in the simulator.
- Report: regression slope and correlation of realized gain `G(chosen) - G(default)` on predicted gain `R(chosen) - R(default)`; the sign-agreement rate; mean realized gain with CI.
- Optimizer's curse control: evaluate the predicted gain with a **fresh** noise seed, different from the one used to select or optimize (review finding 3).
- N sweep (2, 4, 8, 16, 32): plot predicted reward of the selected candidate and its true value against N. Divergence with N is the reward-hacking signature from arXiv 2611.33398.
- Gradient-specific: run K = 5 ascent steps from each anchor; compare `R` gain with true gain; also report how often the refined chunk leaves the trust region boundary. A reward that rises under gradient ascent while truth does not is the direct evidence of exploitation.

### Gate T4. Hacking probes

- PushT: agent disk placed over the uncovered goal region with the block elsewhere (review 2.1); block occluded.
- LIBERO: gripper hovering at the target location without the object; object moved to the wrong receptacle; arm occluding the object; the right motion under the wrong instruction.
- For latent heads: decode the gradient-refined dream and inspect; an ensemble disagreement spike on refined dreams indicates off-manifold exploitation.

### Reporting

One table per reward: T0 AUROC, T1 Spearman/Kendall/regret (real), T2 (dream), T3 slope and realized gain, N-sweep curve. This table is the thesis evidence that the reward does the job it is used for, and it is the comparison instrument between the current reward, the latent head and the pretrained judge.

---

## 7. Recommendation

### 7.1 What to try first

**Option A (first, PushT and LIBERO): spatial latent value head trained on simulator ground truth, with a ranking loss.** This is plan option R2 with four changes:

1. *Spatial input*: attention pooling or a small conv/transformer over the full token grid (`14x14x8` CNN, `28x28x4` SD-VAE) of the last 1 to 2 dream frames plus the current latent, instead of the spatial mean.
2. *Target*: RECAP-style value rather than `t/T`. Value = normalized steps-to-success on successful episodes, floor value on failed ones, plus a success logit; PushT uses coverage directly. `t/T` labels are wrong on failure rollouts (time advances, progress does not).
3. *Ranking loss on branched data*: the T1 data collection produces (state, candidate, `G_out`) tuples. Train with a within-state pairwise or listwise ranking loss in addition to regression, with anchors split by seed between training and validation. This trains the head on exactly the property the loop needs, off the policy distribution.
4. *Dream-domain training and uncertainty*: include dreamed latents for the same actions (as the plan already says), train an ensemble of 3 to 5 heads, and score with a pessimistic bound (mean minus k times std). This is the standard mitigation for both the optimizer's curse and gradient exploitation.

It satisfies R-grad, costs nothing at inference, and needs no dependency change.

**Option B (second, LIBERO only): Robometer-4B as a pixel-space judge and as a teacher.**

- *Judge*: `wm_best_of_n` with Robometer progress (or success probability) on decoded SD-VAE dreams, N = 8. This reproduces Robometer's Appendix G setup with this thesis's world model and gives a language-native reward that uses no simulator privileged information, which matters for the real-robot story.
- *Teacher*: label LIBERO demos, failure rollouts and Phase A rollouts with `lerobot-score` in a separate environment; add the teacher progress as an auxiliary regression target for the latent head, especially on failure and suboptimal episodes where the simulator only provides a sparse success bit. Text-conditioning the head on a frozen sentence embedding lets it inherit paraphrase robustness for LIBERO-Plus language perturbations.
- *Gate*: run T0 and T1 for Robometer on **real** frames before any integration work. If it cannot rank 12-step real branches, keep it only as an episode-level success detector and drop the judge condition.

Why this hybrid rather than a pure pretrained reward:

- The gradient path cannot use a 4B VLM; a student is required anyway.
- In simulation, ground truth is free and strictly better than a teacher wherever it is dense. The teacher earns its place only where ground truth is sparse (failures), for language generality, and as an independent check that does not share the head's blind spots.
- Two rewards with different inputs (latent vs decoded pixels) allow a disagreement veto: accept a refinement only if the judge does not rank the refined dream below the original.

Not recommended as first steps: TOPReward (no sim evidence, 8B, conflicting benchmark results), SARM (needs training, 8 s context and state input do not fit, offers nothing over the latent head), GVL (API cost), RoboReward (episode-level), per-task goal embeddings R1 beyond their role as the reference baseline.

### 7.2 PushT specifically

Train a coverage regressor on the CNN latent grid (Option A without language). Data: baseline rollouts plus branched candidates plus states from `reset_to_state` hacking probes (agent over goal, block elsewhere, labelled with true coverage). Robometer or TOPReward on PushT with an instruction such as "push the gray T-shaped block onto the green T outline" can be run once on real frames as a zero-shot curiosity (T0 only); no positive result should be expected [U].

### 7.3 Concrete integration steps

File names follow `review/VLA_CLOSED_LOOP_PLAN.md` section 4 where it already proposes them. Another agent is editing `scripts/`, `models/`, `data/` and `reward/`; these are proposals, not edits.

1. **Reward interface** (`planning/rewards.py` as planned, or `reward/base.py`). Widen the planned `calibrated(latents, task_id)` so that pixel judges fit too:

   ```python
   @dataclass
   class RewardContext:
       task: str | None            # language instruction
       task_id: int | None
       current_latent: Tensor      # [N, C], real frame at t (or dream frame 0)
       prefix_frames: Tensor | None  # [P, H, W, 3] uint8: episode first frame + subsampled real history

   class RewardModel(Protocol):
       differentiable: bool        # False -> best-of-N only
       needs_pixels: bool          # True -> Dreamer decodes before scoring
       def score(self, dream_latents: Tensor,          # [B, h, N, C]
                 ctx: RewardContext,
                 dream_frames: Tensor | None = None    # [B, h, H, W, 3] if needs_pixels
                 ) -> Tensor: ...                      # [B], higher is better
       def uncertainty(self, ...) -> Tensor | None: ...  # [B], optional (ensemble std)
   ```

   Wrap the existing `LatentReward` as `GlobalLatentReward` so current PushT runs are unchanged.

2. **`scripts/refinement.py`, `Dreamer.score`**: pass the whole dream and a `RewardContext` to the reward instead of slicing `dreamed[:, -reward_frames:]`; decode when `reward.needs_pixels`; refuse `refine_gradient` when `reward.differentiable` is False. Compute `r_now` from dream frame 0 (review 1.5) through the same interface.

3. **`scripts/refinement.py`, `FrameBuffer`**: keep the episode's first frame and a subsampled uint8 history for the judge prefix.

4. **`models/encoder.py`**: add a `with_grad: bool = False` argument to `VAEEncoder.decode` only if a differentiable pixel reward (LIV-style) is ever tried. Not needed for Options A and B.

5. **`reward/progress_head.py`, `reward/train_progress_head.py`** (plan R2): spatial head, task conditioning (40-way embedding first, frozen text embedding second), value + success + ranking losses, ensemble, training on real and dreamed latents. Store the WM checkpoint hash with the head and assert it at load (review 2.4 on stale anchors applies equally to heads).

6. **`reward/pixel_judge.py`**: `RobometerJudge(RewardModel)` with `needs_pixels = True`, `differentiable = False`. Two backends: (a) direct import when the environment has lerobot >= 0.6.0; (b) a client for a small local scoring server (frames + task in, progress and success out) running in the separate environment, which keeps the main environment on lerobot 0.4.3. Build the input as `prefix_frames + decoded dream frames`, capped at 8, and return last-frame progress, or last-frame progress minus progress at the current frame so that the shared prefix cancels.

7. **`scripts/label_with_teacher.py`** (run in the teacher environment): thin wrapper around `lerobot-score` for the LIBERO datasets and rollout datasets, exporting `(episode_index, frame_index, progress, success_probability)` to parquet that `train_progress_head.py` reads. Pin dataset and checkpoint revisions (the scorer records provenance).

8. **`scripts/branching_validation.py`**: implements gates T1 to T3 for any `RewardModel` and any `EnvAdapter`; writes the per-reward table of section 6. Its T1 output doubles as training data for the ranking loss (with disjoint seeds).

9. **`scripts/closed_loop_eval.py`**: `--reward {global_latent, per_task_latent, progress_head, robometer_judge, hybrid}`; log both predicted and (in diagnostic mode) simulator-realized gain per decision; add the N sweep.

10. **Environment**: do not upgrade the main environment. Create `envs/teacher/pyproject.toml` (or a separate uv project) with lerobot >= 0.7.1 and the `robometer` extra, Python 3.12.

Suggested order: (i) `branching_validation.py` on PushT with the current reward, to get the baseline numbers; (ii) PushT coverage head, T1 to T4; (iii) Robometer T0 and T1 on real LIBERO frames in the teacher environment; (iv) LIBERO latent head with sim labels, then with teacher labels as an ablation; (v) judge condition and hybrid veto.

---

## 8. Caveats and open items

- **Short-window resolution** is the main scientific risk (section 1, point 5). Robometer's progress head has 10 bins over a whole task; a 12-step branch moves true progress by a few percent. T1 on real frames answers this before any engineering is spent.
- **Robometer on dreamed frames**: the only evidence is one proof-of-concept task with a far stronger video model [V]. Blurry, mean-regressed dreams may systematically read as "less progress" or hide the object; the T2 domain-shift check measures this.
- **LIBERO overlap is partial**: RBM-1M contains LIBERO-10/Object/Spatial/Goal expert demos and Gaussian-noise failures [V]. Evaluation tasks of this thesis are therefore in the teacher's training distribution; policy-generated failures (pi0.5 failure modes) and LIBERO-Plus perturbations are not. State this when reporting teacher-based results.
- **Image orientation and camera**: which agentview orientation Robometer saw for LIBERO was not verified [U].
- **Latency numbers** for N = 8..32 batched Robometer calls are estimates; only the single-forward 0.6 to 1 s figure comes from the paper [V].
- **Hub checkpoints** `aliangdw/Robometer-4B-LIBERO*` and `jesbu1/robometer-4b-*-libero*` exist but were not inspected [U].
- **lerobot versions**: `rewards/` first appears at tag v0.6.0 and `scoring.py` at v0.7.1 by directory listing [V]; release notes were not read, and the docs under `/en/` may track `main`.
- **Compatibility of Qwen3-VL classes with `transformers 4.57.3`** was not checked [U]; the separate-environment route avoids the question.
- **Sections marked [M]** (VIP, LIV, Rank2Reward, RoboCLIP, ReWiND architecture, PROGRESSOR, Video-Language Critic, RECAP value-function details, SARM CLIP size) were not re-read in this session.
- **LIBERO dense ground truth** (BDDL predicate fraction) and sim state cloning APIs remain [U], as already noted in the plan.
- A reward learned from simulator labels uses privileged information at training time only. This is standard, but the thesis should say so, and the Robometer judge condition is the answer to "what if no simulator labels exist".

## 9. Sources

- lerobot docs: https://huggingface.co/docs/lerobot/en/reward_scoring , https://huggingface.co/docs/lerobot/en/sarm , https://huggingface.co/docs/lerobot/en/robometer , https://huggingface.co/docs/lerobot/en/topreward
- lerobot source (tags v0.4.3 to v0.7.1): https://github.com/huggingface/lerobot (`src/lerobot/rewards/`, `src/lerobot/policies/sarm/`, `pyproject.toml`)
- Robometer: https://arxiv.org/abs/2603.02115 , https://arxiv.org/html/2603.02115v2 , https://huggingface.co/lerobot/Robometer-4B , https://robometer.github.io/
- TOPReward: https://arxiv.org/abs/2602.19313 , https://arxiv.org/html/2602.19313v2
- SARM: https://arxiv.org/abs/2509.25358
- GVL: https://arxiv.org/abs/2411.04549
- ReWiND: https://arxiv.org/abs/2505.10911
- VLAC: https://arxiv.org/abs/2509.15937 , https://huggingface.co/InternRobotics/VLAC
- RoboReward: https://arxiv.org/abs/2601.00675
- RECAP / pi*0.6: https://arxiv.org/abs/2511.14759
- FOREWARN: https://arxiv.org/abs/2502.01828
- Best-of-N reward hacking with inaccurate verifiers: https://arxiv.org/abs/2611.33398
- Not re-read this session: VIP https://arxiv.org/abs/2210.00030 , LIV https://arxiv.org/abs/2306.00958 , Rank2Reward https://arxiv.org/abs/2404.14735 , RoboCLIP https://arxiv.org/abs/2310.07899 , PROGRESSOR https://arxiv.org/abs/2411.17764 , Video-Language Critic https://arxiv.org/abs/2405.19988
