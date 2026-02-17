#!/usr/bin/env python
"""
Generate observations and states from a LIBERO environment episode using a policy.

This script creates an episode for a specific task and suite in the LIBERO environment,
uses a policy to select actions, and saves the observations and states to a file.

Usage:
    python data/libero/vla/generate_episode.py --suite libero_10 --task_id 0 --output_path samples/episode_data.pt
"""

import argparse
from copy import deepcopy
from pathlib import Path

import gymnasium as gym
import numpy as np
import torch
from tqdm import trange

from lerobot.envs.configs import LiberoEnv as LiberoEnvConfig
from lerobot.envs.factory import make_env, make_env_pre_post_processors
from lerobot.envs.utils import add_envs_task, preprocess_observation
from lerobot.policies.factory import make_policy, make_pre_post_processors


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
    """
    print(f"Generating episode for suite={suite}, task_id={task_id}")
    print(f"Using policy: {policy_path}")

    # Create environment config
    env_cfg = LiberoEnvConfig(
        task=suite,
        task_ids=[task_id],
        control_mode="absolute",
        # obs_type="pixels_agent_pos",
        # observation_height=256,
        # observation_width=256,
    )

    # Create the environment
    print("Creating environment...")
    envs = make_env(
        cfg=env_cfg,
        n_envs=1,
        use_async_envs=False,
    )

    # Get the vectorized environment for this task
    vec_env = envs[suite][task_id]

    # Create the policy
    print("Loading policy...")
    from lerobot.configs.policies import PreTrainedConfig

    policy_cfg = PreTrainedConfig.from_pretrained(policy_path)
    policy_cfg.pretrained_path = policy_path
    policy_cfg.device = device

    policy = make_policy(
        cfg=policy_cfg,
        env_cfg=env_cfg,
    )
    policy.eval()

    # Create preprocessors and postprocessors
    preprocessor_overrides = {
        "device_processor": {"device": str(policy.config.device)},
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

    # Run the episode
    print("Running episode...")
    policy.reset()
    observation, info = vec_env.reset(seed=[seed])

    # Storage for episode data
    all_processed_observations = []  # Processed observations for policy
    all_actions = []
    all_rewards = []
    all_dones = []
    all_infos = []
    all_robot_states = []  # Robot state (eef, gripper, joints)

    # Determine max steps
    env_max_steps = vec_env.call("_max_episode_steps")[0]
    if max_steps is None:
        max_steps = env_max_steps

    done = np.array([False])
    step = 0

    progbar = trange(max_steps, desc="Running episode", leave=True)

    while not np.all(done) and step < max_steps:
        # Preprocess observation for policy
        all_robot_states.append(deepcopy(observation["robot_state"]))
        processed_obs = preprocess_observation(observation)
        processed_obs = add_envs_task(vec_env, processed_obs)
        processed_obs = env_preprocessor(processed_obs)
        processed_obs = preprocessor(processed_obs)

        # Store processed observation
        all_processed_observations.append(deepcopy(processed_obs))

        # Get action from policy
        with torch.inference_mode():
            action = policy.select_action(processed_obs)
        action = postprocessor(action)

        # Apply environment postprocessor
        action_transition = {"action": action}
        action_transition = env_postprocessor(action_transition)
        action_env = action_transition["action"]
        
        # randomly perturb action for exploration
        if perturb_prob > 0 and np.random.rand() < perturb_prob:
            action_env += torch.randn_like(action_env) * perturb_scale
        
        all_actions.append(action_env)

        # Step the environment
        action_env_numpy = action_env.to("cpu").numpy()
        observation, reward, terminated, truncated, info = vec_env.step(action_env_numpy)

        all_rewards.append(reward.copy())
        all_infos.append(deepcopy(info))

        done = terminated | truncated | done
        all_dones.append(done.copy())

        # Check for success
        success = False
        if "final_info" in info:
            final_info = info["final_info"]
            if isinstance(final_info, dict) and "is_success" in final_info:
                success = final_info["is_success"]

        step += 1
        progbar.update()
        progbar.set_postfix({"step": step, "success": success})

    progbar.close()

    # Store final processed observation
    final_processed = preprocess_observation(observation)
    final_processed = add_envs_task(vec_env, final_processed)
    final_processed = env_preprocessor(final_processed)
    final_processed = preprocessor(final_processed)
    all_processed_observations.append(deepcopy(final_processed))

    if "observation.state" in final_processed:
        all_robot_states.append(deepcopy(final_processed["observation.state"]))

    # Get task description
    task_description = ""
    if hasattr(vec_env.envs[0], "task_description"):
        task_description = vec_env.envs[0].task_description
    elif hasattr(vec_env.envs[0], "task"):
        task_description = vec_env.envs[0].task

    # Compile episode data
    episode_data = {
        "suite": suite,
        "task_id": task_id,
        "task_description": task_description,
        "seed": seed,
        "n_steps": step,
        "observations": all_processed_observations,
        "actions": np.stack(all_actions, axis=0),  # (n_steps, batch, action_dim)
        "rewards": np.stack(all_rewards, axis=0),  # (n_steps, batch)
        "dones": np.stack(all_dones, axis=0),  # (n_steps, batch)
        "robot_states": all_robot_states if all_robot_states else None,
        "success": bool(all_dones[-1][0]),
    }

    # Check if episode was successful
    for info in all_infos:
        if "final_info" in info:
            final_info = info["final_info"]
            if isinstance(final_info, dict) and "is_success" in final_info:
                episode_data["success"] = bool(final_info["is_success"])
                break

    # Save episode data
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(episode_data, output_path)
    print(f"\nSaved episode data to {output_path}")

    # Print summary
    print(f"\nEpisode Summary:")
    print(f"  Suite: {suite}")
    print(f"  Task ID: {task_id}")
    print(f"  Task: {task_description}")
    print(f"  Steps: {step}")
    print(f"  Success: {episode_data['success']}")
    print(f"  Total reward: {sum(r[0] for r in all_rewards):.4f}")

    # Close environment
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
    )


if __name__ == "__main__":
    main()
