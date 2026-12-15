# lerobot 0.4.3 to 0.7.1 upgrade (Phase 0.3)

Branch `feat/lerobot-upgrade`. Implements Phase 0.3 of `REWARD_IMPL_PLAN.md`. The GPU gate
(Phase 0.4) is not run here; its commands are in section 6.

## 1. What changed

### Resolved stack (`uv.lock`)

| Package | Before | After | Note |
|---|---|---|---|
| Python | >= 3.11 | >= 3.12, `.python-version` = 3.12 | lerobot 0.7.1 requires 3.12 |
| lerobot | 0.4.3, editable `./lerobot` | 0.7.1, git tag `v0.7.1` (commit `059f344`) | extras `dataset, diffusion, pusht, libero, pi, smolvla, xvla, robometer` |
| torch | 2.7.1 (CUDA 12.6 wheels) | 2.10.0 (CUDA 12.8 wheels on Linux) | see below |
| torchvision | 0.22.1 | 0.25.0 | |
| torchcodec | 0.5 | 0.10.0 | the release built for torch 2.10 |
| transformers | 4.57.3 | 5.22.2 | pinned `>=5.22,<5.23` by lerobot |
| diffusers | 0.35.2 | 0.39.0 | lerobot's `diffusion` extra: `>=0.38,<0.40` |
| huggingface-hub | 0.35.3 | 1.33.0 | |
| datasets | 4.1.1 | 5.0.1 | |
| draccus | 0.10.0 | 0.11.6 | ships a top-level `tests` package, see 1.4 |
| accelerate | 1.12.0 | 1.16.0 | |
| numpy | 2.4.0 (yanked) | 2.5.5 | |
| gym-pusht | 0.1.5+ | 0.1.8 | with `pygame-ce` 2.5.8 instead of `pygame` |
| sentence-transformers | absent | 6.3.0 | frozen text encoder for the value head |
| pyarrow, pandas | 22.0.0, 2.3.3 (transitive) | same versions, now direct dependencies | parquet I/O for labels and scores |
| hf-libero | absent | 0.1.6 (Linux only) | `libero` extra |

### `pyproject.toml`

- `requires-python = ">=3.12"`, ruff `target-version = "py312"`, mypy `python_version = "3.12"`.
- `lerobot[dataset,diffusion,pusht,libero,pi,smolvla,xvla,robometer]` from
  `{ git = "https://github.com/huggingface/lerobot", tag = "v0.7.1" }`. Extra names checked in the
  tag's `pyproject.toml`: `pi` covers pi0 and pi0.5, `diffusion` is now a separate extra (it carries
  diffusers), and `dataset` carries `datasets`, `av`, `torchcodec`, `pandas` and `pyarrow`. `libero`
  only installs `hf-libero` on Linux, so LIBERO cannot run on macOS.
- `diffusers>=0.38,<0.40` and `transformers>=5.22,<5.23`, matching lerobot's pins.
- New: `sentence-transformers>=5.0`, `pyarrow>=21`, `pandas>=2.2.3`.
- `[tool.uv]`:
  - `exclude-dependencies = ["pygame"]`: gym-pusht still requests `pygame`, lerobot's `pusht`
    extra supplies `pygame-ce`, which provides the same module. lerobot's own pyproject has the
    same rule, but `[tool.uv]` settings of a dependency do not apply to this project.
  - `constraint-dependencies`: `torch>=2.10,<2.11` and `torchcodec>=0.10,<0.11`.
  - `environments`: the lock covers Linux x86_64 (the A100 cluster) and macOS arm64 only. Linux
    ARM64 is excluded because lerobot requires TorchCodec >= 0.11 there (first release with aarch64
    wheels), which needs torch >= 2.11. Windows is not used.

**Why torch moved.** lerobot 0.7.1 declares `torch>=2.7`, and the first lock kept torch 2.7.1.
But importing `lerobot.policies` (which every policy import does) imports Praxis, whose
`praxis_core/layers.py` calls `torch.compile(..., options={"test_configs.force_filter_reduction_configs": True})`
at import time. torch 2.7.1, 2.8.0 and 2.9.1 reject that option with a `RuntimeError`; 2.10.0
accepts it (checked by running the call under each version). 2.10 is therefore the lowest torch
that works, and its PyPI Linux wheel is still a CUDA 12 build (12.8), unlike torch >= 2.11.
TorchCodec does not declare its torch dependency, and lerobot alone would resolve TorchCodec 0.17
(built for torch >= 2.11) on Linux; the constraint pins the 0.10 release built for torch 2.10.

### 1.3 Code changes

| File | Change |
|---|---|
| `models/encoder.py` | transformers 5 port, see the API table. What each encoder computes is unchanged. |
| `data/loader.py` | `lerobot.transforms` import; `LeRobotDataset`/`LeRobotDatasetMetadata` from `lerobot.datasets`; new optional `root=` argument (local dataset directory, used by the tests). |
| `scripts/closed_loop_eval.py`, `scripts/closed_loop_gates.py` | `LeRobotDatasetMetadata` imported from `lerobot.datasets`. Nothing else needed porting (section 2). |
| `data/libero/vla/episode_utils.py` | `add_envs_task` removed upstream; canonical-observation path; task strings via `vec_env.call`; `check_success` reads `info["is_success"]`. |
| `data/libero/vla/generate_episode.py` | `LiberoEnvConfig`; stores the raw 8-D `observation.state` per step instead of the nested `robot_state` dict (which 0.7.1 envs no longer return). |
| `scripts/libero_video_comparison.py`, `scripts/metaworld_video_comparison.py`, `data/egocentric/streaming_dataset.py` | Import paths only (`lerobot.transforms`, `lerobot.sim.integrations.metaworld`). These files belong to no other track. |
| `tests/__init__.py` | New, see 1.4. |
| `tests/test_lerobot_api.py` | New, 18 tests, see section 3. |
| `README.md`, `docs/getting-started.md`, `docs/usage.md` | Install sections: Python 3.12, git-tag lerobot, conda path via `uv export`. |
| `.gitignore`, `.python-version` | `.python-version` (3.12) is now committed. |

`scripts/recalibrate_reward_env.py` and `data/utils.py` use no lerobot API directly (the former goes
through `closed_loop_eval.load_policy` and `closed_loop_gates.rollout_policy_frames`), so they are
unchanged. `data/utils.py` reads `dataset.meta.stats` and `<key>_is_pad`, both unchanged.

### 1.4 `tests/` package shadowing

draccus 0.11 installs a top-level `tests` package into site-packages. The repo's `tests/` had no
`__init__.py`, so it was a namespace package and `from tests.conftest import ...` resolved to
draccus's copy (`ImportError: cannot import name 'randomize'`). `tests/__init__.py` makes it a
regular package, and pytest puts the repo root first on `sys.path`.

## 2. API mapping, 0.4.3 to 0.7.1

Every entry was checked against the v0.7.1 source and the v0.4.3 source (cloned side by side).

| Used by | 0.4.3 | 0.7.1 | Action |
|---|---|---|---|
| closed loop | `policy._queues`, `DiffusionPolicy.reset()` keys `observation.state`, `action`, `observation.images` | same | none |
| closed loop | `lerobot.policies.utils.populate_queues(queues, batch, exclude_keys=None)` | same signature and behaviour (docstring added) | none |
| closed loop | `DiffusionModel._prepare_global_conditioning(batch)` | same | none |
| closed loop | `DiffusionModel.conditional_sample(batch_size, global_cond, generator, noise)` | same signature; the generator still drives both the prior and the DDPM step noise. Only changes: `noise.to(device, dtype)`, and the action dim read through a helper | none |
| closed loop | `lerobot.policies.factory.make_pre_post_processors(cfg, pretrained_path=, preprocessor_overrides=, dataset_stats=)` | same; still also exported from `lerobot.policies` | none |
| closed loop | preprocessor output is transition-shaped (`action: None`, `next.reward`, `info`, ...) | same | the existing `startswith("observation")` filter still needed |
| closed loop | `lerobot.envs.utils.preprocess_observation` | same for PushT (`pixels` -> `observation.image`, `agent_pos` -> `observation.state`); asserts became `ValueError`; unknown ndarray keys now pass through as `observation.<key>` | none |
| closed loop | `lerobot.utils.constants.OBS_IMAGES`, `OBS_STATE` | same values | none |
| datasets | `lerobot.datasets.lerobot_dataset.LeRobotDataset`, `LeRobotDatasetMetadata` | still importable there; canonical home `lerobot.datasets` (`LeRobotDatasetMetadata` lives in `dataset_metadata.py`) | owned files import from `lerobot.datasets` |
| datasets | `LeRobotDataset(repo_id, episodes=, delta_timestamps=, image_transforms=, video_backend=)`, `<key>_is_pad`, `meta.stats`, `meta.fps`, `meta.features` | same | none |
| datasets | `lerobot.datasets.transforms.ImageTransforms`, `ImageTransformsConfig` | moved to `lerobot.transforms`; `ImageTransforms` now wraps `BatchedImageTransforms`; config gained `backend`, `gpu_compile`, `gpu_chunk_size`; default transform set unchanged; the frames of one clip still share one parameter draw | import path |
| LIBERO | `lerobot.envs.configs.LiberoEnv` | renamed `LiberoEnvConfig` (`task`, `task_ids`, `control_mode` unchanged) | import |
| LIBERO | `make_env(cfg, n_envs, use_async_envs)` -> `{suite: {task_id: SyncVectorEnv}}` | same signature and nesting; values are `lerobot.sim.LocalVectorEnv` | see next rows |
| LIBERO | `vec_env.envs[0].task_description` | no `.envs`; `vec_env.call("task_description")` (after a reset) | `_task_strings` helper |
| LIBERO | raw obs `{"pixels": {...}, "robot_state": {...}}` + `LiberoProcessorStep` in the env preprocessor (180 degree flip, 8-D state) | env returns LeRobot keys already flipped, with the 8-D `observation.state`; env processor is the identity; `env.metadata["canonical_observations"] = True` | `prepare_canonical_observation` when that flag is set |
| LIBERO | `lerobot.envs.utils.add_envs_task` | removed; `lerobot_eval.rollout` sets `observation["task"]` from `env.call(...)` inline | local helper |
| LIBERO | `info["final_info"]["is_success"]` | `info["is_success"]` every step, no autoreset | `check_success` accepts both |
| metaworld | `lerobot.envs.metaworld.MetaworldEnv`, `TASK_POLICY_MAPPING` | `lerobot.sim.integrations.metaworld` (same class) | import path |
| XVLA encoder | vendored Florence2, `policy.model.vlm._encode_image(x)` | transformers `Florence2Model`; lerobot's XVLA calls `vlm.get_image_features(x).pooler_output` | `XVLAEncoder._encode_image` wraps the new call, with the old dtype cast |
| PI05 encoder | `PaliGemmaForConditionalGeneration.vision_tower`, `.multi_modal_projector` | only under `.model` | `paligemma.model.vision_tower` |
| PI05 encoder | checkpoint keys `...paligemma.model.vision_tower.vision_model.*` matched the 4.57 module | transformers 5.6 flattened SigLIP: module keys are `vision_tower.*` | remap `vision_tower.vision_model.` -> `vision_tower.` (lerobot's `rename_legacy_vision_model_keys` does the same for its policies) |
| PI05 encoder | `vision_config.torch_dtype = "float32"` | `dtype` | renamed (lerobot did the same) |
| SmolVLA encoder | `from_pretrained(..., torch_dtype=)` | `dtype=` (`torch_dtype` still accepted with a deprecation warning) | renamed |
| V-JEPA2 / DINOv3 encoders | `AutoModel`, `AutoVideoProcessor`, `AutoImageProcessor`, `get_vision_features`, `last_hidden_state`, `num_register_tokens` | same | none |

## 3. What was verified

All on CPU (macOS arm64), no weights downloaded.

- `uv lock` resolves with lerobot 0.7.1 on Python 3.12 (lock for Linux x86_64 and macOS arm64, 169 packages); `uv sync` installs it.
- `uv run pytest tests`: 73 passed (55 existing, 18 new).
- `uv run ruff check` on the touched files: no new findings (the remaining ones were there before; the new test file is clean).
- `tests/test_lerobot_api.py`:
  - scans the repo's AST for every `from lerobot ... import` and imports each symbol (a missing
    optional simulator such as metaworld or hf-libero on macOS is skipped, a missing lerobot
    module or attribute fails);
  - signature checks for the queue, diffusion, processor, dataset and env APIs;
  - a `DiffusionPolicy` built from a PushT-shaped config with random weights: queues, global
    conditioning, `conditional_sample` determinism under a generator, `generate_full_chunk` and
    `generate_chunks` from `closed_loop_eval.py`, and the `select_action` path of `closed_loop_gates.py`;
  - the `lerobot/diffusion_pusht` hub config and saved processors (skips unless cached; cached here);
  - a local two-episode dataset: `episodes=`, `delta_timestamps`, `*_is_pad`, `meta.stats`,
    `create_lerobot_dataset` with and without augmentation, and that the frames of one clip get the
    same augmentation;
  - tiny transformers models: PaliGemma tower layout, the PI05 legacy-key remap end to end,
    SmolVLM vision model + connector, V-JEPA2 `get_vision_features`, DINOv3 token layout.
- Checked by hand, not in the tests (they need the network):
  - `lerobot/diffusion_pusht` `model.safetensors` header (read with `get_safetensors_metadata`,
    no weights): all 213 tensor names and shapes match a 0.7.1 `DiffusionPolicy` state dict.
  - `lerobot/pi05_libero_finetuned` header against a 0.7.1 `PI05Policy` built on the meta device:
    after the SigLIP rename (applied by lerobot's load pre-hook), 812 of 813 keys match; the last,
    `embed_tokens.weight`, is filled from `lm_head.weight` by lerobot's own remap.
  - The same header against `PI05Encoder` (meta device): all 439 vision-tower and projector tensors
    map, output still 256 tokens x 2048 channels.
  - The full closed-loop policy path with the real hub processors and random weights: same seed,
    same chunk.
  - `lerobot/pi05_libero_finetuned` and `lerobot/pi05_libero_finetuned_v044` currently resolve to the
    same commit (`7152f13`).

## 4. Not verified

- **Anything on GPU or with real weights.** Whether the baseline success rate is preserved is the
  Phase 0.4 gate. Expected sources of per-seed differences: torch 2.7.1 -> 2.10.0 kernels and RNG,
  and diffusers 0.35 -> 0.39 `DDPMScheduler`.
- **The cluster's NVIDIA driver with CUDA 12.8 wheels.** torch 2.7.1 used CUDA 12.6 wheels. CUDA 12
  minor-version compatibility should cover a driver that ran 12.6, but this was not checked.
  `nvidia-smi` is the first gate step.
- **LIBERO at runtime.** `hf-libero` installs only on Linux, so `make_env` with `LiberoEnvConfig`,
  the canonical observation keys, `check_success` and the `generate_episode.py` port were checked
  against the source only.
- **XVLA encoder numerics.** transformers' `Florence2Model.get_image_features(...).pooler_output`
  replaces the vendored `_encode_image`. lerobot made the same swap in its own XVLA policy, which
  suggests the same computation, but outputs were not compared (the old code no longer installs).
- **The conda / `pip install --no-deps -r requirements.lock.txt` path** in the README was not run.
- `models/provenance.py` records `lerobot.version` (0.7.1) but `sha` is now `null`: the package is
  no longer a git checkout. The commit is pinned in `uv.lock`. Reading it from the dist-info's
  `direct_url.json` would restore it; that file is outside this track.

## 5. Left for other tracks

- `data/libero/vla/construct_perturbed_lerobot_dataset.py` (LIBERO track) still imports
  `from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig`, which fails on 0.7.1. Fix:
  `from lerobot.envs.configs import LiberoEnvConfig`. It uses `episode_utils.run_episode_loop`,
  which is already ported. The test lists this import as pending (`PENDING_ELSEWHERE`); remove the
  entry once fixed. Done in `feat/libero-integration` (`review/LIBERO_INTEGRATION.md`): the 0.4.x
  fallback is removed and `PENDING_ELSEWHERE` is empty.
- Any new code that builds LIBERO observations should expect canonical keys
  (`observation.images.image`, `observation.images.image2`, `observation.state` 8-D), already
  rotated by 180 degrees. The env preprocessor no longer flips them.

## 6. Gate commands (Phase 0.4, GPU, run by the user)

On the cluster, from the repo root. `uv` path shown; with conda, activate `hal` (recreated with
Python 3.12 as in the README) and replace `uv run python` with `python`.

### 6.0 Environment

```bash
nvidia-smi                       # driver must support CUDA 12.8 wheels
uv sync --locked
uv run python -c "import torch, lerobot, transformers; print(torch.__version__, torch.cuda.is_available(), lerobot.__version__, transformers.__version__)"
uv run pytest tests
```

Expected: `2.10.0 True 0.7.1 5.22.2`, and 73 tests passing.

### 6.1 Pre-upgrade baseline (Phase 0.2, skip if already recorded)

Run on the commit before this branch, in its own worktree and environment (lerobot 0.4.3):

```bash
REPO=$(pwd)
git worktree add --detach ../hal-pre-upgrade d391978   # last commit before this branch
cd ../hal-pre-upgrade
git clone https://github.com/huggingface/lerobot.git lerobot && git -C lerobot checkout v0.4.3
uv sync
uv run python scripts/closed_loop_eval.py --condition baseline --seed_base 5000 --num_episodes 100 \
    --label pre_upgrade --output_dir "$REPO/eval_output/upgrade_gate/pre_upgrade"
cd "$REPO"
```

### 6.2 Post-upgrade baseline, same seeds

```bash
uv run python scripts/closed_loop_eval.py --condition baseline --seed_base 5000 --num_episodes 100 \
    --label post_upgrade --output_dir eval_output/upgrade_gate/post_upgrade
```

The log line `[policy] lerobot/diffusion_pusht processors=pretrained` must say `pretrained`. If it
says `reconstructed`, the saved processors failed to load: stop and look at the processors first
(review 1.14).

### 6.3 Compare

Pass criterion: the post-upgrade success rate lies inside the exact binomial 95% CI of the
pre-upgrade run. `baseline_rate` checks a reference value against a run's CI, so give it the
pre-upgrade results and the post-upgrade rate:

```bash
POST=$(uv run python -c "import json; print(json.load(open('eval_output/upgrade_gate/post_upgrade/results.json'))['aggregate']['success_rate'])")
uv run python scripts/closed_loop_gates.py --gate baseline_rate \
    --results eval_output/upgrade_gate/pre_upgrade/results.json --reference_success "$POST"
```

Paired view (Wilson CIs, exact McNemar, Wilcoxon on max coverage):

```bash
uv run python scripts/analyze_closed_loop.py \
    eval_output/upgrade_gate/pre_upgrade/results.json \
    eval_output/upgrade_gate/post_upgrade/results.json \
    --primary pre_upgrade post_upgrade --output_dir eval_output/upgrade_gate/analysis
```

Per-seed agreement (reported, not a pass criterion):

```bash
uv run python - <<'EOF'
import json
load = lambda p: {e["seed"]: e for e in json.load(open(p))["episodes"]}
a = load("eval_output/upgrade_gate/pre_upgrade/results.json")
b = load("eval_output/upgrade_gate/post_upgrade/results.json")
seeds = sorted(a.keys() & b.keys())
agree = sum(a[s]["success"] == b[s]["success"] for s in seeds)
flips = [(s, a[s]["success"], b[s]["success"]) for s in seeds if a[s]["success"] != b[s]["success"]]
print(f"{len(seeds)} shared seeds, success agreement {agree}/{len(seeds)}")
print("pre", sum(a[s]["success"] for s in seeds), "post", sum(b[s]["success"] for s in seeds))
print("flipped (seed, pre, post):", flips)
EOF
```

### 6.4 pi0.5 on LIBERO, one episode

Needs a GPU node with EGL. The model is about 7.5 GB and is downloaded on first use.

```bash
export MUJOCO_GL=egl
uv run python data/libero/vla/generate_episode.py --suite libero_10 --task_id 0 \
    --policy_path lerobot/pi05_libero_finetuned --control_mode relative --device cuda \
    --output_path eval_output/upgrade_gate/pi05_libero_10_task0.pt
```

Pass criterion: the policy loads, the episode runs to termination, and the summary prints a
task string and a success flag. One episode says nothing about the success rate. The load log
must not list missing vision or projector keys.

Cross-check with lerobot's own evaluator (independent of this repo's episode code):

```bash
uv run lerobot-eval --policy.path=lerobot/pi05_libero_finetuned --env.type=libero \
    --env.task=libero_10 --env.task_ids='[0]' --eval.n_episodes=1 --eval.batch_size=1 \
    --output_dir eval_output/upgrade_gate/lerobot_eval_pi05
```

`lerobot/pi05_libero_finetuned_v044` currently points at the same commit; use it if the plain
name stops resolving.

If 6.3 fails, check the policy processors first (review 1.14), then the scheduler: compare a
handful of seeds with `--num_episodes 5` under diffusers 0.35 and 0.39 with torch fixed.
