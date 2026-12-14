"""Shared utilities for LIBERO episode generation.

Functions used by both generate_episode.py and construct_perturbed_lerobot_dataset.py.
"""

from copy import deepcopy

import numpy as np
import torch
from lerobot.envs import make_env_pre_post_processors, prepare_canonical_observation, preprocess_observation
from lerobot.policies import make_pre_post_processors


def make_preprocessors(policy_cfg, policy_path: str, env_cfg):
    """Create policy and environment pre/post processors.

    Returns:
        (preprocessor, postprocessor, env_preprocessor, env_postprocessor)
    """
    preprocessor_overrides = {
        "device_processor": {"device": str(policy_cfg.device)},
    }
    preprocessor, postprocessor = make_pre_post_processors(
        policy_cfg=policy_cfg,
        pretrained_path=policy_path,
        preprocessor_overrides=preprocessor_overrides,
    )
    env_preprocessor, env_postprocessor = make_env_pre_post_processors(
        env_cfg=env_cfg,
        policy_cfg=policy_cfg,
    )
    return preprocessor, postprocessor, env_preprocessor, env_postprocessor


def _task_strings(vec_env) -> list[str]:
    """Per-env task strings, as lerobot 0.7.1's rollout infers them (it removed `add_envs_task`)."""
    try:
        return list(vec_env.call("task_description"))
    except (AttributeError, NotImplementedError):
        try:
            return list(vec_env.call("task"))
        except (AttributeError, NotImplementedError):
            return [""] * vec_env.num_envs


def preprocess_obs(observation, vec_env, env_preprocessor, preprocessor):
    """Run the standard 4-step observation preprocessing pipeline.

    lerobot 0.7.1 sim envs (`LocalVectorEnv`) already return LeRobot keys, with LIBERO images
    rotated by 180 degrees and the 8-D state built (the job of the 0.4 `LiberoProcessorStep`);
    they only need the conversion to tensors. Other envs still go through `preprocess_observation`.

    Returns:
        Preprocessed observation dict ready for policy input.
    """
    if vec_env.metadata.get("canonical_observations", False):
        obs = prepare_canonical_observation(observation)
    else:
        obs = preprocess_observation(observation)
    obs["task"] = _task_strings(vec_env)
    obs = env_preprocessor(obs)
    obs = preprocessor(obs)
    return obs


def run_episode_loop(
    vec_env,
    policy,
    preprocessor,
    postprocessor,
    env_preprocessor,
    env_postprocessor,
    seed: int,
    perturb_prob: float = 0.0,
    perturb_scale: float = 0.0,
    max_steps: int | None = None,
) -> dict:
    """Run a full episode rollout.

    Args:
        vec_env: Vectorized environment for a single task.
        policy: Policy to use for action selection.
        preprocessor: Policy input preprocessor.
        postprocessor: Policy output postprocessor.
        env_preprocessor: Environment-specific observation preprocessor.
        env_postprocessor: Environment-specific action postprocessor.
        seed: Random seed for environment reset.
        perturb_prob: Probability of perturbing the action at each step.
        perturb_scale: Gaussian noise scale for perturbations.
        max_steps: Max steps to run (None = environment default).

    Returns:
        Dict with keys:
            observations: list of processed obs dicts (length n_steps + 1, includes final)
            actions: list of numpy arrays, one per step (shape: (action_dim,))
            rewards: list of numpy arrays, one per step
            dones: list of numpy arrays, one per step
            infos: list of info dicts, one per step
            n_steps: number of steps executed
    """
    env_max_steps = vec_env.call("_max_episode_steps")[0]
    if max_steps is None:
        max_steps = env_max_steps

    policy.reset()
    observation, _ = vec_env.reset(seed=[seed])

    all_observations = []
    all_actions = []
    all_rewards = []
    all_dones = []
    all_infos = []

    done = np.array([False])
    step = 0

    while not np.all(done) and step < max_steps:
        processed = preprocess_obs(observation, vec_env, env_preprocessor, preprocessor)
        all_observations.append(deepcopy(processed))

        with torch.inference_mode():
            action = policy.select_action(processed)
        action = postprocessor(action)

        action_transition = env_postprocessor({"action": action})
        action_env = action_transition["action"]

        if perturb_prob > 0 and np.random.rand() < perturb_prob:
            action_env = action_env + torch.randn_like(action_env) * perturb_scale

        all_actions.append(action_env.cpu().numpy().flatten())

        action_env_numpy = action_env.cpu().numpy()
        observation, reward, terminated, truncated, info = vec_env.step(action_env_numpy)

        all_rewards.append(reward.copy())
        all_dones.append((terminated | truncated | done).copy())
        all_infos.append(deepcopy(info))

        done = terminated | truncated | done
        step += 1

    # Final observation
    final_obs = preprocess_obs(observation, vec_env, env_preprocessor, preprocessor)
    all_observations.append(deepcopy(final_obs))

    return {
        "observations": all_observations,
        "actions": all_actions,
        "rewards": all_rewards,
        "dones": all_dones,
        "infos": all_infos,
        "n_steps": step,
    }


def get_task_description(vec_env) -> str:
    """Extract the task description string from a vectorized environment (after a reset)."""
    tasks = _task_strings(vec_env)
    return tasks[0] if tasks else ""


def check_success(infos: list) -> bool:
    """Return True if any info dict reports is_success.

    lerobot 0.7.1 vector envs put `is_success` (one bool per env) in every step's info and do not
    autoreset; Gymnasium vector envs put it in `final_info` at the end of the episode.
    """
    for info in infos:
        final_info = info.get("final_info")
        if isinstance(final_info, dict) and "is_success" in final_info:
            return bool(np.any(final_info["is_success"]))
        if "is_success" in info and np.any(info["is_success"]):
            return True
    return False
