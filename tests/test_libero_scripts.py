"""LIBERO data scripts under lerobot 0.7.1: the LiberoEnvConfig name and the init-state fix.

data/libero/vla/*.py run as scripts (their sibling modules are imported by
name), so they are loaded here with that directory on sys.path. lerobot's
make_env, policy and processors are replaced by stubs; nothing downloads.
"""

import ast
import importlib.util
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
VLA = REPO / "data" / "libero" / "vla"


def _imports(path: Path) -> list[tuple[str, str]]:
    tree = ast.parse(path.read_text())
    return [(n.module, a.name) for n in ast.walk(tree) if isinstance(n, ast.ImportFrom) and n.module
            for a in n.names]


@pytest.mark.parametrize("script", ["construct_perturbed_lerobot_dataset.py", "generate_episode.py"])
def test_scripts_use_liberoenvconfig(script):
    imports = _imports(VLA / script)
    assert ("lerobot.envs.configs", "LiberoEnvConfig") in imports
    assert not any(name == "LiberoEnv" for _, name in imports), "0.4.x name LiberoEnv still imported"
    src = (VLA / script).read_text()
    assert "LiberoEnv(" not in src and "LiberoEnvConfig(" in src


def test_lerobot_has_liberoenvconfig_only():
    configs = pytest.importorskip("lerobot.envs.configs")
    assert hasattr(configs, "LiberoEnvConfig") and not hasattr(configs, "LiberoEnv")
    cfg = configs.LiberoEnvConfig(task="libero_10", task_ids=[0], control_mode="absolute")
    assert cfg.task_ids == [0] and cfg.control_mode == "absolute" and cfg.init_states


def _load(name: str):
    sys.path.insert(0, str(VLA))
    try:
        spec = importlib.util.spec_from_file_location(f"libero_vla_{name}", VLA / f"{name}.py")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
    finally:
        sys.path.remove(str(VLA))
    return mod


class _LiberoEnv071:
    """lerobot 0.7.1 LiberoEnv as far as the init state goes."""

    def __init__(self, n=50):
        self._init_states = [object()] * n
        self.init_state_id = 0
        self.episode_index = 0


class _LocalVectorEnv:
    def __init__(self, env):
        self._envs = [env]


class _Stop(Exception):
    pass


@pytest.mark.parametrize("seed,explicit,expected", [(0, None, 0), (7, None, 7), (57, None, 7), (7, 3, 3)])
def test_generate_episode_sets_the_init_state(monkeypatch, seed, explicit, expected):
    pytest.importorskip("lerobot")
    mod = _load("generate_episode")
    env = _LiberoEnv071()
    monkeypatch.setattr(mod, "make_env", lambda cfg, n_envs, use_async_envs: {cfg.task: {0: _LocalVectorEnv(env)}})

    def stop(*a, **k):  # the env is set up; stop before loading a policy
        raise _Stop

    monkeypatch.setattr(mod.PreTrainedConfig, "from_pretrained", stop)
    with pytest.raises(_Stop):
        mod.generate_episode(suite="libero_10", task_id=0, seed=seed, device="cpu", init_state_id=explicit)
    assert env.init_state_id == expected and env.episode_index == expected
