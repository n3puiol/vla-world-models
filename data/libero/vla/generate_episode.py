#!/usr/bin/env python
"""
Generate observations and states from a LIBERO environment episode using a policy.

This script creates an episode for a specific task and suite in the LIBERO environment,
uses a policy to select actions, and saves the observations and states to a file.

The episode starts from init state `--init_state_id`, by default
`seed % n_init_states`. lerobot builds this script's `n_envs=1` env fresh for
every call, so without setting it every episode would start from init state 0
(review/LIBERO_PREREQS.md, section 3).

Usage:
    python data/libero/vla/generate_episode.py --suite libero_10 --task_id 0 --output_path samples/episode_data.pt
"""

import argparse
from copy import deepcopy
from pathlib import Path

import numpy as np
import torch
from episode_utils import check_success, get_task_description, make_preprocessors, preprocess_obs
from init_states import init_state_for_episode, inner_libero_envs, n_init_states, set_vec_env_init_state
from lerobot.configs import PreTrainedConfig
from lerobot.envs import make_env
from lerobot.envs.configs import LiberoEnvConfig  # named LiberoEnv in lerobot 0.4.3
from lerobot.policies import make_policy
from lerobot.utils.constants import OBS_STATE
from tqdm import trange


def generate_episode(
    suite: str = "libero_10",
    task_id: int = 0,
    policy_path: str = "lerobot/xvla-libero",
    output_path: str = "samples/episode_data.pt",
    device: str = "cuda",
    seed: int = 0,
    max_steps: int | None = None,
    perturb_prob: float = 0.0,
    perturb_scale: float = 0.2,
    control_mode: str = "absolute",
    init_state_id: int | None = None,
):
    """
    Generate an episode from the LIBERO environment using a policy.

    Args:
        suite: LIBERO suite name (e.g., libero_10, libero_spatial, libero_object, libero_goal, libero_90)
        task_id: Task ID within the suite
        policy_path: Path to the pretrained policy (HuggingFace hub or local path)
        output_path: Path to save the episode data
        device: Device to run inference on
        seed: Random seed for reproducibility
        max_steps: Maximum steps per episode (None uses environment default)
        perturb_prob: Probability of perturbing action at each step (0.0 to disable)
        perturb_scale: Scale of Gaussian noise added when perturbing actions
        init_state_id: LIBERO init state of the episode (None: seed % n_init_states)
    """
    print(f"Generating episode for suite={suite}, task_id={task_id}")
    print(f"Using policy: {policy_path}")

    # Create environment config
    env_cfg = LiberoEnvConfig(
        task=suite,
        task_ids=[task_id],
        control_mode=control_mode,
    )

    # Create the environment
    print("Creating environment...")
    envs = make_env(cfg=env_cfg, n_envs=1, use_async_envs=False)
    vec_env = envs[suite][task_id]
    # Without this, the freshly built env starts from init state 0 on every call
    n_states = n_init_states(inner_libero_envs(vec_env)[0])
    if init_state_id is None:
        init_state_id = init_state_for_episode(seed, n_states)
    set_vec_env_init_state(vec_env, init_state_id)
    print(f"Init state {init_state_id} of {n_states}")

    # Create the policy
    print("Loading policy...")
    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path
    policy_cfg.device = device

    policy = make_policy(cfg=policy_cfg, env_cfg=env_cfg)
    policy.eval()

    # Create preprocessors
    preprocessor, postprocessor, env_preprocessor, env_postprocessor = make_preprocessors(
        policy_cfg=policy_cfg,
        policy_path=policy_path,
        env_cfg=env_cfg,
    )

    # Raw (unnormalized) robot state, captured before preprocessing. lerobot 0.7.1 envs no longer
    # expose the nested robot_state dict; they return the 8-D state (eef pos, eef axis-angle,
    # gripper qpos) that the 0.4 LiberoProcessorStep built from it.
    all_robot_states = []

    print("Running episode...")
    env_max_steps = vec_env.call("_max_episode_steps")[0]
    if max_steps is None:
        max_steps = env_max_steps

    policy.reset()
    observation, _ = vec_env.reset(seed=[seed])

    all_processed_observations = []
    all_actions = []
    all_rewards = []
    all_dones = []
    all_infos = []

    done = np.array([False])
    step = 0

    progbar = trange(max_steps, desc="Running episode", leave=True)

    while not np.all(done) and step < max_steps:
        all_robot_states.append(deepcopy(observation[OBS_STATE]))

        processed = preprocess_obs(observation, vec_env, env_preprocessor, preprocessor)
        all_processed_observations.append(deepcopy(processed))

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
        progbar.update()
        progbar.set_postfix({"step": step, "success": check_success(all_infos)})

    progbar.close()

    # Final observation
    final_processed = preprocess_obs(observation, vec_env, env_preprocessor, preprocessor)
    all_processed_observations.append(deepcopy(final_processed))

    if "observation.state" in final_processed:
        all_robot_states.append(deepcopy(final_processed["observation.state"]))

    task_description = get_task_description(vec_env)
    success = check_success(all_infos)

    # Compile episode data
    episode_data = {
        "suite": suite,
        "task_id": task_id,
        "task_description": task_description,
        "seed": seed,
        "init_state_id": init_state_id,
        "n_init_states": n_states,
        "n_steps": step,
        "observations": all_processed_observations,
        "actions": np.stack(all_actions, axis=0) if all_actions else np.empty((0,)),
        "rewards": np.stack(all_rewards, axis=0) if all_rewards else np.empty((0,)),
        "dones": np.stack(all_dones, axis=0) if all_dones else np.empty((0,)),
        "robot_states": all_robot_states if all_robot_states else None,
        "success": success,
    }

    # Save episode data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(episode_data, output_path)
    print(f"\nSaved episode data to {output_path}")

    # Print summary
    total_reward = sum(r[0] for r in all_rewards) if all_rewards else 0.0
    print("\nEpisode Summary:")
    print(f"  Suite: {suite}")
    print(f"  Task ID: {task_id}")
    print(f"  Task: {task_description}")
    print(f"  Init state: {init_state_id} of {n_states}")
    print(f"  Steps: {step}")
    print(f"  Success: {success}")
    print(f"  Total reward: {total_reward:.4f}")

    vec_env.close()

    return episode_data


def main():
    parser = argparse.ArgumentParser(
        description="Generate observations and states from a LIBERO environment episode"
    )
    parser.add_argument(
        "--suite",
        type=str,
        default="libero_10",
        help="LIBERO suite name (libero_10, libero_spatial, libero_object, libero_goal, libero_90)",
    )
    parser.add_argument(
        "--task_id",
        type=int,
        default=0,
        help="Task ID within the suite",
    )
    parser.add_argument(
        "--policy_path",
        type=str,
        default="lerobot/xvla-libero",
        help="Path to pretrained policy (HuggingFace hub or local path)",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="samples/episode_data.pt",
        help="Path to save the episode data",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=0,
        help="Random seed for reproducibility",
    )
    parser.add_argument(
        "--max_steps",
        type=int,
        default=None,
        help="Maximum steps per episode (None uses environment default)",
    )
    parser.add_argument(
        "--perturb_prob",
        type=float,
        default=0.0,
        help="Probability of perturbing action at each step (0.0 to disable)",
    )
    parser.add_argument(
        "--perturb_scale",
        type=float,
        default=0.2,
        help="Scale of Gaussian noise added when perturbing actions",
    )
    parser.add_argument(
        "--control_mode",
        type=str,
        default="absolute",
        choices=["absolute", "relative"],
        help="Control mode for the environment (absolute or relative)",
    )

    parser.add_argument(
        "--init_state_id",
        type=int,
        default=None,
        help="LIBERO init state of the episode (default: seed % number of init states)",
    )

    args = parser.parse_args()

    generate_episode(
        suite=args.suite,
        task_id=args.task_id,
        policy_path=args.policy_path,
        output_path=args.output_path,
        device=args.device,
        seed=args.seed,
        max_steps=args.max_steps,
        perturb_prob=args.perturb_prob,
        perturb_scale=args.perturb_scale,
        control_mode=args.control_mode,
        init_state_id=args.init_state_id,
    )


if __name__ == "__main__":
    main()
