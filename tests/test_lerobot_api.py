"""The lerobot (0.7.1) and transformers (5.x) APIs this repo relies on.

Everything runs on CPU without downloading weights: policies are built from configs with
random weights, datasets are written to a temporary directory, and the transformers models
use tiny configs. The only hub-dependent test reads small JSON files from the local cache
and skips when they are absent.
"""

import ast
import importlib
import inspect
from pathlib import Path

import numpy as np
import pytest
import torch

REPO = Path(__file__).resolve().parent.parent

# Imports known to be broken by the upgrade in files owned by another work track; each one is
# reported in review/LEROBOT_UPGRADE.md. A listed import that resolves again is not an error.
PENDING_ELSEWHERE = {
    ("lerobot.envs.configs", "LiberoEnv"): "data/libero/vla/construct_perturbed_lerobot_dataset.py (LIBERO track)",
}


# ---------------------------------------------------------------------------
# Every lerobot import in the repo resolves
# ---------------------------------------------------------------------------


def _repo_lerobot_imports() -> dict[tuple[str, str | None], set[str]]:
    uses: dict[tuple[str, str | None], set[str]] = {}
    skip = {"lerobot", ".venv", "website", "vjepa2"}
    for f in REPO.rglob("*.py"):
        rel = f.relative_to(REPO)
        if rel.parts[0] in skip or rel.parts[0].startswith("."):
            continue
        try:
            tree = ast.parse(f.read_text())
        except (SyntaxError, UnicodeDecodeError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module and node.module.split(".")[0] == "lerobot":
                for alias in node.names:
                    uses.setdefault((node.module, alias.name), set()).add(str(rel))
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    if alias.name.split(".")[0] == "lerobot":
                        uses.setdefault((alias.name, None), set()).add(str(rel))
    return uses


def test_every_repo_lerobot_import_resolves():
    uses = _repo_lerobot_imports()
    assert uses, "no lerobot imports found; the scan is broken"
    broken = []
    for (module, name), files in sorted(uses.items(), key=str):
        try:
            mod = importlib.import_module(module)
            if name is not None:
                getattr(mod, name)
        except ModuleNotFoundError as e:
            # An optional simulator (metaworld, hf-libero on macOS) is not a lerobot API break
            if e.name and not e.name.startswith("lerobot"):
                continue
            broken.append((module, name, sorted(files), repr(e)))
        except (ImportError, AttributeError) as e:
            broken.append((module, name, sorted(files), repr(e)))
    unexpected = [b for b in broken if (b[0], b[1]) not in PENDING_ELSEWHERE]
    assert not unexpected, "\n".join(f"{m}.{n} in {f}: {e}" for m, n, f, e in unexpected)


def test_constants():
    from lerobot.utils.constants import ACTION, OBS_IMAGE, OBS_IMAGES, OBS_STATE

    assert OBS_IMAGE == "observation.image"
    assert OBS_IMAGES == "observation.images"
    assert OBS_STATE == "observation.state"
    assert ACTION == "action"


# ---------------------------------------------------------------------------
# Signatures the closed loop relies on
# ---------------------------------------------------------------------------


def _params(fn) -> dict:
    return inspect.signature(fn).parameters


def test_policy_signatures():
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionModel, DiffusionPolicy
    from lerobot.policies.factory import ProcessorConfigKwargs, make_policy, make_pre_post_processors
    from lerobot.policies.utils import populate_queues

    assert list(_params(populate_queues))[:2] == ["queues", "batch"]
    cs = _params(DiffusionModel.conditional_sample)
    assert {"batch_size", "global_cond", "generator"} <= set(cs)
    assert list(_params(DiffusionModel._prepare_global_conditioning)) == ["self", "batch"]
    assert hasattr(DiffusionPolicy, "from_pretrained") and hasattr(DiffusionPolicy, "reset")
    assert {"policy_cfg", "pretrained_path"} <= set(_params(make_pre_post_processors))
    assert {"preprocessor_overrides", "dataset_stats"} <= set(ProcessorConfigKwargs.__annotations__)
    assert {"cfg", "env_cfg"} <= set(_params(make_policy))


def test_dataset_and_env_signatures():
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata
    from lerobot.envs import make_env, make_env_pre_post_processors
    from lerobot.envs.configs import LiberoEnvConfig

    ds = _params(LeRobotDataset.__init__)
    assert {"repo_id", "root", "episodes", "image_transforms", "delta_timestamps", "video_backend"} <= set(ds)
    assert {"repo_id", "root"} <= set(_params(LeRobotDatasetMetadata.__init__))
    assert list(_params(make_env))[:3] == ["cfg", "n_envs", "use_async_envs"]
    assert {"env_cfg", "policy_cfg"} <= set(_params(make_env_pre_post_processors))
    cfg = LiberoEnvConfig(task="libero_10", task_ids=[0], control_mode="absolute")
    assert cfg.type == "libero" and cfg.task_ids == [0]


def test_preprocess_observation_pusht():
    from lerobot.envs.utils import preprocess_observation
    from lerobot.utils.constants import OBS_IMAGE, OBS_STATE

    obs = {
        "pixels": np.full((96, 96, 3), 255, dtype=np.uint8),
        "agent_pos": np.array([100.0, 200.0]),
    }
    batch = preprocess_observation(obs)
    assert set(batch) == {OBS_IMAGE, OBS_STATE}
    assert batch[OBS_IMAGE].shape == (1, 3, 96, 96) and batch[OBS_IMAGE].dtype == torch.float32
    assert torch.all(batch[OBS_IMAGE] == 1.0)
    assert batch[OBS_STATE].shape == (1, 2)


def test_prepare_canonical_observation():
    """LIBERO observations from lerobot 0.7.1 vector envs (data/libero/vla/episode_utils.py)."""
    from lerobot.envs import prepare_canonical_observation

    obs = {
        "observation.images.image": np.zeros((1, 8, 8, 3), dtype=np.uint8),
        "observation.state": np.zeros((1, 8), dtype=np.float32),
    }
    out = prepare_canonical_observation(obs)
    assert out["observation.images.image"].shape == (1, 3, 8, 8)
    assert out["observation.images.image"].dtype == torch.float32
    assert out["observation.state"].shape == (1, 8)


# ---------------------------------------------------------------------------
# Diffusion policy on CPU: the closed loop's private-API path
# ---------------------------------------------------------------------------


def _tiny_pusht_policy():
    from lerobot.configs import FeatureType, NormalizationMode, PolicyFeature
    from lerobot.policies.diffusion.configuration_diffusion import DiffusionConfig
    from lerobot.policies.diffusion.modeling_diffusion import DiffusionPolicy
    from lerobot.policies.factory import make_pre_post_processors

    cfg = DiffusionConfig(
        input_features={
            "observation.image": PolicyFeature(type=FeatureType.VISUAL, shape=(3, 96, 96)),
            "observation.state": PolicyFeature(type=FeatureType.STATE, shape=(2,)),
        },
        output_features={"action": PolicyFeature(type=FeatureType.ACTION, shape=(2,))},
        normalization_mapping={
            "VISUAL": NormalizationMode.MEAN_STD,
            "STATE": NormalizationMode.MIN_MAX,
            "ACTION": NormalizationMode.MIN_MAX,
        },
        n_obs_steps=2,
        horizon=16,
        n_action_steps=8,
        crop_shape=(84, 84),
        pretrained_backbone_weights=None,  # no torchvision download
        down_dims=(32, 64, 128),
        num_inference_steps=4,
        device="cpu",
    )
    torch.manual_seed(0)
    policy = DiffusionPolicy(cfg).eval()
    stats = {
        "observation.image": {"mean": torch.full((3, 1, 1), 0.5), "std": torch.full((3, 1, 1), 0.25)},
        "observation.state": {"min": torch.zeros(2), "max": torch.full((2,), 512.0)},
        "action": {"min": torch.zeros(2), "max": torch.full((2,), 512.0)},
    }
    pre, post = make_pre_post_processors(cfg, dataset_stats=stats)
    return policy, pre, post


def _fill_queues(policy, pre, seed=0):
    """The observation half of scripts/closed_loop_eval.run_episode."""
    from lerobot.envs.utils import preprocess_observation
    from lerobot.policies.utils import populate_queues
    from lerobot.utils.constants import OBS_IMAGES

    rng = np.random.default_rng(seed)
    obs = {"pixels": rng.integers(0, 256, (96, 96, 3), dtype=np.uint8), "agent_pos": np.array([100.0, 300.0])}
    batch = pre(preprocess_observation(obs))
    batch = {k: v for k, v in batch.items() if k.startswith("observation")}
    batch[OBS_IMAGES] = torch.stack([batch[key] for key in policy.config.image_features], dim=-4)
    policy._queues = populate_queues(policy._queues, batch)


def test_diffusion_queues_and_conditional_sample():
    from lerobot.utils.constants import ACTION, OBS_IMAGES, OBS_STATE

    policy, pre, _ = _tiny_pusht_policy()
    policy.reset()
    assert set(policy._queues) == {OBS_STATE, ACTION, OBS_IMAGES}
    _fill_queues(policy, pre)
    assert len(policy._queues[OBS_STATE]) == policy.config.n_obs_steps
    assert len(policy._queues[ACTION]) == 0

    stacked = {k: torch.stack(list(policy._queues[k]), dim=1) for k in (OBS_STATE, OBS_IMAGES)}
    assert stacked[OBS_IMAGES].shape == (1, 2, 1, 3, 96, 96)
    with torch.no_grad():
        cond = policy.diffusion._prepare_global_conditioning(stacked)
        assert cond.ndim == 2 and cond.shape[0] == 1
        a = policy.diffusion.conditional_sample(1, global_cond=cond, generator=torch.Generator().manual_seed(7))
        b = policy.diffusion.conditional_sample(1, global_cond=cond, generator=torch.Generator().manual_seed(7))
        c = policy.diffusion.conditional_sample(1, global_cond=cond, generator=torch.Generator().manual_seed(8))
    assert a.shape == (1, policy.config.horizon, 2)
    assert torch.equal(a, b), "the generator must fully determine the sample (DDPM step noise included)"
    assert not torch.equal(a, c)


def test_closed_loop_chunk_generation():
    from scripts.closed_loop_eval import generate_chunks, generate_full_chunk

    policy, pre, post = _tiny_pusht_policy()
    policy.reset()
    _fill_queues(policy, pre)
    c1 = generate_full_chunk(policy, post, torch.Generator().manual_seed(0))
    c2 = generate_full_chunk(policy, post, torch.Generator().manual_seed(0))
    assert c1.shape == (policy.config.horizon, 2)
    assert torch.equal(c1, c2)
    # Postprocessor unnormalizes MIN_MAX actions into env units: [-1, 1] -> [0, 512]
    assert c1.min() >= -1e-3 and c1.max() <= 512 + 1e-3
    many = generate_chunks(policy, post, torch.Generator().manual_seed(0), n=3)
    assert many.shape == (3, policy.config.horizon, 2)


def test_select_action_path():
    """scripts/closed_loop_gates.rollout_policy_frames feeds the raw preprocessor output."""
    from lerobot.envs.utils import preprocess_observation

    policy, pre, post = _tiny_pusht_policy()
    policy.reset()
    obs = {"pixels": np.zeros((96, 96, 3), dtype=np.uint8), "agent_pos": np.array([10.0, 20.0])}
    with torch.inference_mode():
        action = policy.select_action(pre(preprocess_observation(obs)))
    assert post(action.squeeze(0)).shape == (2,)
    assert len(policy._queues["action"]) == policy.config.n_action_steps - 1


def _cached_policy_snapshot(repo_id: str) -> Path | None:
    """Local snapshot directory holding a policy's config, processor JSONs and every normalizer
    `state_file` they reference, or None if any of them is not in the HF cache. Nothing is fetched."""
    import json

    from huggingface_hub import try_to_load_from_cache

    def cached(filename: str) -> Path | None:
        path = try_to_load_from_cache(repo_id, filename)
        return Path(path) if isinstance(path, str) else None

    files = {name: cached(name) for name in ("config.json", "policy_preprocessor.json", "policy_postprocessor.json")}
    if not all(files.values()):
        return None
    for name in ("policy_preprocessor.json", "policy_postprocessor.json"):
        for step in json.loads(files[name].read_text()).get("steps", []):
            if step.get("state_file") and cached(step["state_file"]) is None:
                return None
    snapshots = {path.parent for path in files.values()}
    return snapshots.pop() if len(snapshots) == 1 else None


_PUSHT_SNAPSHOT = _cached_policy_snapshot("lerobot/diffusion_pusht")


@pytest.mark.skipif(
    _PUSHT_SNAPSHOT is None,
    reason="lerobot/diffusion_pusht config, processors or their state files not in the local HF cache",
)
def test_hub_diffusion_pusht_config_and_processors():
    """The published config and saved processors still load (weights are not needed).

    Loads from the cached snapshot directory, so no Hub request is made.
    """
    from lerobot.configs import PreTrainedConfig
    from lerobot.policies.factory import make_pre_post_processors

    cfg = PreTrainedConfig.from_pretrained(_PUSHT_SNAPSHOT)
    assert type(cfg).__name__ == "DiffusionConfig"
    assert (cfg.n_obs_steps, cfg.horizon, cfg.n_action_steps) == (2, 16, 8)
    cfg.device = "cpu"
    pre, post = make_pre_post_processors(
        cfg, pretrained_path=_PUSHT_SNAPSHOT,
        preprocessor_overrides={"device_processor": {"device": "cpu"}},
    )
    names = [type(s).__name__ for s in pre.steps]
    assert "NormalizerProcessorStep" in names and "DeviceProcessorStep" in names
    assert "UnnormalizerProcessorStep" in [type(s).__name__ for s in post.steps]
    norm = next(s for s in pre.steps if type(s).__name__ == "NormalizerProcessorStep")
    assert any(k.startswith("observation.state") for k in norm.state_dict())  # state file loaded


# ---------------------------------------------------------------------------
# Dataset API used by data/loader.py
# ---------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tiny_dataset(tmp_path_factory):
    from lerobot.datasets import LeRobotDataset

    root = tmp_path_factory.mktemp("lerobot") / "tiny"
    features = {
        "observation.image": {"dtype": "image", "shape": (32, 32, 3), "names": ["height", "width", "channel"]},
        "observation.state": {"dtype": "float32", "shape": (2,), "names": None},
        "action": {"dtype": "float32", "shape": (2,), "names": None},
    }
    ds = LeRobotDataset.create("local/tiny", fps=10, features=features, root=root, use_videos=False)
    rng = np.random.default_rng(0)
    for ep in range(2):
        for i in range(8):
            ds.add_frame({
                "observation.image": rng.integers(0, 256, (32, 32, 3), dtype=np.uint8),
                "observation.state": np.array([ep, i], np.float32),
                "action": np.array([i, -i], np.float32),
                "task": "push the T",
            })
        ds.save_episode()
    ds.finalize()
    return root


def _data_config():
    from data.utils import LeRobotDataConfig

    return LeRobotDataConfig(
        repo_id="local/tiny",
        sequence_keys=[],
        image_key="observation.image",
        action_key="action",
        state_key="observation.state",
        task_key="task",
    )


def test_dataset_delta_timestamps_episodes_and_padding(tiny_dataset):
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

    meta = LeRobotDatasetMetadata("local/tiny", root=tiny_dataset)
    assert meta.fps == 10 and meta.total_episodes == 2
    assert {"mean", "std", "min", "max"} <= set(meta.stats["action"])
    ds = LeRobotDataset(
        "local/tiny", root=tiny_dataset, episodes=[1],
        delta_timestamps={"observation.image": [-0.2, -0.1, 0.0, 0.1, 0.2], "action": [0.0, 0.1, 0.2]},
    )
    assert len(ds) == 8  # episode 1 only
    first, last = ds[0], ds[len(ds) - 1]
    assert int(first["episode_index"]) == 1
    assert first["observation.image"].shape == (5, 3, 32, 32)
    assert first["observation.image_is_pad"].tolist() == [True, True, False, False, False]
    assert last["observation.image_is_pad"].tolist() == [False, False, False, True, True]
    assert last["action_is_pad"].tolist() == [False, True, True]
    assert first["task"] == "push the T"


def test_create_lerobot_dataset(tiny_dataset):
    from data.loader import create_lerobot_dataset, observation_collate_fn

    ds = create_lerobot_dataset(
        _data_config(), horizon=4, horizon_skip=2, augment=False, episodes=[0], root=str(tiny_dataset),
    )
    assert len(ds) == 8
    obs = ds[len(ds) - 1]
    assert obs.image.shape == (4, 224, 224, 3)  # 2 history + 2 future frames
    assert obs.action.shape == (2, 2)
    assert obs.future_is_pad.tolist() == [False, True]
    batch = observation_collate_fn([ds[0], ds[1]])
    assert batch["future_is_pad"].shape == (2, 2)

    aug = create_lerobot_dataset(
        _data_config(), horizon=4, horizon_skip=2, augment=True, episodes=[0], root=str(tiny_dataset),
    )
    assert aug[0].image.shape == (4, 224, 224, 3)


def test_image_transforms_share_one_draw_across_frames():
    """The world model sees a temporally consistent augmentation of each clip."""
    from lerobot.transforms import ImageTransforms, ImageTransformsConfig

    tf = ImageTransforms(ImageTransformsConfig(enable=True, max_num_transforms=3, random_order=True))
    frame = torch.rand(3, 32, 32)
    torch.manual_seed(0)
    out = tf(frame.expand(4, 3, 32, 32).clone())
    assert out.shape == (4, 3, 32, 32)
    for t in range(1, 4):
        torch.testing.assert_close(out[t], out[0])


# ---------------------------------------------------------------------------
# transformers 5.x APIs used by models/encoder.py (tiny configs, random weights)
# ---------------------------------------------------------------------------


def _tiny_paligemma():
    from transformers.models.auto import CONFIG_MAPPING
    from transformers.models.paligemma.modeling_paligemma import PaliGemmaForConditionalGeneration

    c = CONFIG_MAPPING["paligemma"]()
    tc, vc = c.text_config, c.vision_config
    tc.hidden_size, tc.intermediate_size, tc.num_attention_heads, tc.head_dim = 32, 32, 2, 16
    tc.num_hidden_layers, tc.num_key_value_heads, tc.vocab_size = 1, 1, 64
    vc.image_size, vc.patch_size, vc.hidden_size, vc.intermediate_size = 32, 8, 16, 32
    vc.num_hidden_layers, vc.num_attention_heads, vc.projection_dim = 1, 2, 32
    torch.manual_seed(0)
    return PaliGemmaForConditionalGeneration(config=c)


def test_paligemma_vision_tower_layout():
    """PI05Encoder: transformers 5 keeps the tower under `.model`, flattened (no `vision_model`)."""
    m = _tiny_paligemma()
    tower, proj = m.model.vision_tower, m.model.multi_modal_projector
    out = tower(torch.zeros(1, 3, 32, 32)).last_hidden_state
    assert out.shape == (1, 16, 16)
    assert proj(out).shape == (1, 16, 32)
    assert any(k.startswith("model.vision_tower.embeddings.") for k in m.state_dict())
    assert not any("vision_tower.vision_model." in k for k in m.state_dict())


def test_pi05_encoder_loads_legacy_vision_keys(monkeypatch):
    """PI05 checkpoints store `...vision_tower.vision_model.*`; the encoder must map every tensor."""
    import safetensors.torch
    import transformers.utils

    from models.encoder import _PI05_VISION_KEY_PREFIX, PI05Encoder

    target = _tiny_paligemma()
    source = {}
    g = torch.Generator().manual_seed(1)
    for k, v in target.state_dict().items():
        if k.startswith("model.vision_tower.") or k.startswith("model.multi_modal_projector."):
            legacy = k[len("model."):].replace("vision_tower.", "vision_tower.vision_model.", 1)
            source[_PI05_VISION_KEY_PREFIX + legacy] = torch.randn(v.shape, generator=g)
    monkeypatch.setattr(transformers.utils, "cached_file", lambda *a, **kw: "unused")
    monkeypatch.setattr(safetensors.torch, "load_file", lambda path: source)
    PI05Encoder._load_vision_weights(target, "fake/pi05")
    sd = target.state_dict()
    for k, v in source.items():
        new = "model." + k[len(_PI05_VISION_KEY_PREFIX):].replace("vision_tower.vision_model.", "vision_tower.")
        torch.testing.assert_close(sd[new], v)


def test_smolvlm_vision_model_and_connector():
    from transformers import SmolVLMConfig, SmolVLMForConditionalGeneration

    cfg = SmolVLMConfig(
        vision_config={"hidden_size": 16, "intermediate_size": 32, "num_hidden_layers": 1,
                       "num_attention_heads": 2, "image_size": 64, "patch_size": 16},
        text_config={"hidden_size": 32, "intermediate_size": 32, "num_hidden_layers": 1,
                     "num_attention_heads": 2, "num_key_value_heads": 1, "vocab_size": 64},
        scale_factor=2,
    )
    vlm = SmolVLMForConditionalGeneration(cfg)
    vis = vlm.model.vision_model(torch.zeros(1, 3, 64, 64)).last_hidden_state
    assert vlm.model.connector(vis).shape == (1, 4, 32)


def test_vjepa2_get_vision_features_and_dinov3():
    from transformers import DINOv3ViTConfig, DINOv3ViTModel, VJEPA2Config, VJEPA2Model

    vj = VJEPA2Model(VJEPA2Config(
        crop_size=32, patch_size=16, tubelet_size=2, frames_per_clip=4, hidden_size=16,
        num_hidden_layers=1, num_attention_heads=2, mlp_ratio=2, pred_hidden_size=16,
        pred_num_hidden_layers=1, pred_num_attention_heads=2, pred_num_mask_tokens=2,
    ))
    feats = vj.get_vision_features(pixel_values_videos=torch.zeros(1, 4, 3, 32, 32))
    assert feats.shape == (1, 2 * 2 * 2, 16)  # T/tubelet * (32/16)^2 patches
    dino = DINOv3ViTModel(DINOv3ViTConfig(
        image_size=32, patch_size=16, hidden_size=16, intermediate_size=32,
        num_hidden_layers=1, num_attention_heads=2, num_register_tokens=4,
    ))
    out = dino(pixel_values=torch.zeros(1, 3, 32, 32)).last_hidden_state
    assert out.shape == (1, 1 + 4 + 4, 16)  # CLS + registers + patches


def test_encoder_transformers_entry_points():
    from transformers import (
        AutoImageProcessor,
        AutoModel,
        AutoVideoProcessor,
        Florence2Model,
        SmolVLMForConditionalGeneration,
    )
    from transformers.modeling_utils import PreTrainedModel

    for cls in (AutoImageProcessor, AutoModel, AutoVideoProcessor):
        assert hasattr(cls, "from_pretrained")
    # XVLAEncoder: lerobot 0.7.1 builds its VLM from transformers' Florence2Model
    assert hasattr(Florence2Model, "get_image_features")
    # SmolVLAEncoder passes `dtype=` (transformers 5 renamed `torch_dtype`)
    assert issubclass(SmolVLMForConditionalGeneration, PreTrainedModel)
    src = inspect.getsource(PreTrainedModel.from_pretrained)
    assert "dtype" in src
