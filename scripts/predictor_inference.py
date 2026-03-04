#!/usr/bin/env python
"""
Inference script for the Predictor model.

This script loads episode data saved by generate_observation.py and uses
the Predictor model to predict future frames.

Usage:
    python scripts/predictor_inference.py \
        --episode_path samples/episode_data.pt \
        --checkpoint_path checkpoints/predictor/checkpoint_latest.pt \
        --output_path samples/predictions.pt
"""

import argparse
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from tqdm import trange

from models import PredictorConfig
from models.predictor import Predictor


def load_predictor(checkpoint_path: str, device: str = "cuda") -> Predictor:
    """
    Load the Predictor model from a checkpoint.

    Args:
        checkpoint_path: Path to the checkpoint file
        device: Device to load the model on

    Returns:
        Loaded Predictor model
    """
    print(f"Loading checkpoint from {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)

    # Extract config from checkpoint
    config_dict = checkpoint.get("config", {})
    model_config_dict = config_dict.get("model_config", {})

    # Remove non-serializable or deprecated fields
    model_config_dict.pop("dtype", None)
    model_config_dict.pop("use_scalar_tokenizer", None)

    # Ensure new fields have defaults for old checkpoints
    model_config_dict.setdefault("max_action_dim", 32)
    model_config_dict.setdefault("max_state_dim", 32)

    # Create config
    config = PredictorConfig(**model_config_dict)
    config.device = device

    # Create model
    model = Predictor(config)

    # Load weights
    state_dict = checkpoint["model_state_dict"]

    # Handle compiled model state dict (remove _orig_mod. prefix)
    new_state_dict = {}
    for k, v in state_dict.items():
        if k.startswith("_orig_mod."):
            new_state_dict[k[len("_orig_mod.") :]] = v
        else:
            new_state_dict[k] = v

    # strict=False: checkpoint only contains trainable params (frozen encoder weights
    # are re-initialized from pretrained sources on model construction)
    missing, unexpected = model.load_state_dict(new_state_dict, strict=False)
    if unexpected:
        raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected}")
    if missing:
        print(f"Keys not in checkpoint (using pretrained init): {len(missing)} keys")
    model.to(device)
    model.eval()

    print(f"Loaded model with config: horizon={config.horizon}, horizon_skip={config.horizon_skip}")
    return model


def extract_all_images(
    observations: list,
    image_size: tuple[int, int] = (224, 224),
) -> list[np.ndarray]:
    """
    Extract images from all observations and normalize to [-1, 1] HWC float32.

    Args:
        observations: List of observation dictionaries
        image_size: Target image size (H, W)

    Returns:
        List of normalized float32 HWC images in [-1, 1] range
    """
    images = []
    is_processed_format = False

    for i, obs in enumerate(observations):
        img = None

        # Try processed observation format (observation.images.*)
        for key in obs.keys():
            if key.startswith("observation.images."):
                img = obs[key]
                is_processed_format = True
                if isinstance(img, torch.Tensor):
                    img = img.cpu().numpy()
                if img.ndim == 4:
                    img = img[0]
                # CHW -> HWC
                if img.ndim == 3 and img.shape[0] in [1, 3]:
                    img = np.transpose(img, (1, 2, 0))
                # Convert to uint8 from any normalization range
                if img.dtype != np.uint8:
                    img_min, img_max = img.min(), img.max()
                    if img_max - img_min > 1e-8:
                        img = (img - img_min) / (img_max - img_min) * 255
                    else:
                        img = np.zeros_like(img)
                    img = img.clip(0, 255).astype(np.uint8)
                break

        # Try raw observation format (pixels dict)
        if img is None and "pixels" in obs:
            pixels = obs["pixels"]
            if isinstance(pixels, dict):
                for cam_name in ["image", "agentview_image"]:
                    if cam_name in pixels:
                        img = pixels[cam_name]
                        break
                else:
                    img = list(pixels.values())[0]
            else:
                img = pixels
            if isinstance(img, np.ndarray) and img.ndim == 4:
                img = img[0]

        if img is not None:
            # Flip for LIBERO - skip if already processed by LeRobot
            if not is_processed_format:
                img = img[::-1, ::-1].copy()
            # Resize
            if img.shape[:2] != image_size:
                img = cv2.resize(img, (image_size[1], image_size[0]))
            # Normalize to [-1, 1]
            img = img.astype(np.float32) / 127.5 - 1.0
            images.append(img)

    return images


def preprocess_observations(
    observations: list,
    horizon: int,
    horizon_skip: int,
    start_frame: int = 0,
    image_size: tuple[int, int] = (224, 224),
) -> dict[str, torch.Tensor]:
    """
    Preprocess observations for a single start_frame (history + future window).
    """
    images = extract_all_images(observations, image_size=image_size)

    # Select frames: range(-horizon, horizon, horizon_skip)
    relative_indices = list(range(-horizon, horizon, horizon_skip))
    selected_indices = [start_frame + idx for idx in relative_indices]

    # Clamp to bounds
    selected_indices = [max(0, min(idx, len(images) - 1)) for idx in selected_indices]
    selected_images = [images[i] for i in selected_indices]

    images_tensor = torch.from_numpy(np.stack(selected_images, axis=0))
    images_tensor = images_tensor.unsqueeze(0)  # [B, T, H, W, C]
    return {"image": images_tensor}


def preprocess_actions(
    actions: np.ndarray,
    horizon: int,
    horizon_skip: int,
    start_frame: int = 0,
) -> torch.Tensor:
    """
    Preprocess actions from episode data.

    Follows the delta_timestamps pattern from data/loader.py:
        action_key: [t / fps for t in range(0, horizon, horizon_skip)]

    This means we select actions from start_frame to start_frame + horizon
    with step horizon_skip (future actions only).

    Args:
        actions: Action array of shape (n_steps, batch, action_dim) or (n_steps, action_dim)
        horizon: Number of frames in the horizon window
        horizon_skip: Frame skip interval
        start_frame: The "current" frame index (t=0 reference point)

    Returns:
        Action tensor of shape [B, T, action_dim]
    """
    # Handle different shapes
    if actions.ndim == 3:
        actions = actions[:, 0, :]  # (n_steps, action_dim)

    # Select actions following delta_timestamps pattern: range(0, horizon, horizon_skip)
    # This gives future actions only, starting from start_frame
    relative_indices = list(range(0, horizon, horizon_skip))
    selected_indices = [start_frame + idx for idx in relative_indices]

    # Ensure indices are within bounds
    max_needed = max(selected_indices)
    if max_needed >= len(actions):
        print(f"Warning: Not enough actions. Need up to {max_needed}, have {len(actions)}")
        # Clamp to available actions
        selected_indices = [min(idx, len(actions) - 1) for idx in selected_indices]

    print(f"Action indices (relative to t=0): {relative_indices}")
    print(f"Action indices (absolute): {selected_indices}")

    selected_actions = actions[selected_indices]
    # print("Actions", selected_actions)

    # Convert to tensor [B, T, action_dim]
    actions_tensor = torch.from_numpy(selected_actions).float()
    actions_tensor = actions_tensor.unsqueeze(0)  # Add batch dimension

    return actions_tensor


def _quat2axisangle(quat):
    """
    Copied from robosuite: https://github.com/ARISE-Initiative/robosuite/blob/eafb81f54ffc104f905ee48a16bb15f059176ad3/robosuite/utils/transform_utils.py#L490C1-L512C55
    """
    # clip quaternion
    if quat[3] > 1.0:
        quat[3] = 1.0
    elif quat[3] < -1.0:
        quat[3] = -1.0

    den = np.sqrt(1.0 - quat[3] * quat[3])
    if math.isclose(den, 0.0):
        # This is (close to) a zero degree rotation, immediately return
        return np.zeros(3)

    return (quat[:3] * 2.0 * math.acos(quat[3])) / den


def preprocess_state(robot_states: list, start_frame: int = 0) -> torch.Tensor | None:
    """
    Preprocess robot state from episode data.

    Args:
        robot_states: List of robot state dictionaries
        start_frame: Starting frame index

    Returns:
        State tensor of shape [B, state_dim] or None
    """
    if not robot_states or start_frame >= len(robot_states):
        return None

    state = robot_states[start_frame]

    # Handle tensor format (from processed observations)
    if isinstance(state, torch.Tensor):
        state_tensor = state.float()
        # Remove batch dimension if present, then add back
        if state_tensor.ndim > 1:
            state_tensor = state_tensor.squeeze(0)
        state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension [1, state_dim]
        return state_tensor

    # Handle numpy array format
    if isinstance(state, np.ndarray):
        state_tensor = torch.from_numpy(state).float()
        if state_tensor.ndim > 1:
            state_tensor = state_tensor.squeeze(0)
        state_tensor = state_tensor.unsqueeze(0)
        return state_tensor

    # Handle dict format (legacy raw observations)
    # Extract relevant state components (ensure all are 1D)
    state_components = []

    def to_flat_array(x):
        """Convert to flat 1D numpy array."""
        if x is None:
            return None
        if isinstance(x, torch.Tensor):
            x = x.cpu().numpy()
        if isinstance(x, np.ndarray):
            return x.flatten()
        return np.array([x]).flatten()

    if "eef" in state:
        eef = state["eef"]
        if "pos" in eef and eef["pos"] is not None:
            state_components.append(to_flat_array(eef["pos"]))
        if "quat" in eef and eef["quat"] is not None:
            state_components.append(_quat2axisangle(to_flat_array(eef["quat"])))

    if "gripper" in state:
        gripper = state["gripper"]
        if "qpos" in gripper and gripper["qpos"] is not None:
            # Use first element of gripper qpos as scalar
            qpos = to_flat_array(gripper["qpos"])
            if qpos is not None:
                state_components.append(qpos)  # Just first element

    if not state_components:
        return None

    # Concatenate state components (all should be 1D now)
    state_array = np.concatenate(state_components)
    state_tensor = torch.from_numpy(state_array).float()
    state_tensor = state_tensor.unsqueeze(0)  # Add batch dimension

    return state_tensor


def run_inference(
    model: Predictor,
    episode_data: dict,
    start_frame: int = 0,
    device: str = "cuda",
    decode_to_images: bool = True,
) -> dict:
    """
    Run inference on episode data.

    Args:
        model: Predictor model
        episode_data: Episode data dictionary
        start_frame: Starting frame index
        device: Device to run inference on
        decode_to_images: Whether to decode predictions to images

    Returns:
        Dictionary with predictions and metadata
    """
    config = model.config
    horizon = config.horizon
    horizon_skip = config.horizon_skip

    # Get observations (try multiple keys for compatibility)
    observations = episode_data.get("observations", [])
    if not observations:
        observations = episode_data.get("observations_raw", [])
    if not observations:
        observations = episode_data.get("observations_processed", [])
    actions = episode_data.get("actions", None)
    robot_states = episode_data.get("robot_states", None)

    if not observations:
        raise ValueError("No observations found in episode data")

    # Preprocess inputs
    print("Preprocessing observations...")
    obs_tensor = preprocess_observations(
        observations,
        horizon=horizon,
        horizon_skip=horizon_skip,
        start_frame=start_frame,
    )
    obs_tensor = {k: v.to(device) for k, v in obs_tensor.items()}

    # Preprocess actions
    actions_tensor = None
    action_mask = None
    if actions is not None:
        print("Preprocessing actions...")
        actions_tensor = preprocess_actions(
            actions,
            horizon=horizon,
            horizon_skip=horizon_skip,
            start_frame=start_frame,
        )
        action_mask = torch.ones_like(actions_tensor, dtype=torch.bool)
        actions_tensor = actions_tensor.to(device)
        action_mask = action_mask.to(device)

    # Preprocess state
    state_tensor = None
    state_mask = None
    if robot_states:
        print("Preprocessing state...")
        state_tensor = preprocess_state(robot_states, start_frame=start_frame)
        if state_tensor is not None:
            state_mask = torch.ones_like(state_tensor, dtype=torch.bool)
            state_tensor = state_tensor.to(device)
            state_mask = state_mask.to(device)

    print(f"State {state_tensor}")

    print(f"Input shapes - obs: {obs_tensor['image'].shape}, actions: {actions_tensor.shape if actions_tensor is not None else None}, state: {state_tensor.shape if state_tensor is not None else None}")

    # Run inference
    print("Running inference...")
    with torch.inference_mode():
        predictions = model.predict_future(
            observation=obs_tensor,
            actions=actions_tensor,
            state=state_tensor,
            action_mask=action_mask,
            state_mask=state_mask,
            decode_to_images=decode_to_images,
            denoise_steps=24,
        )

    # Move predictions to CPU
    predictions = predictions.cpu()

    # Extract ground truth future frames for comparison
    # Image tensor follows range(-horizon, horizon, horizon_skip):
    #   - First h frames (indices 0 to h-1): history from t=-horizon to t=0
    #   - Next h frames (indices h to 2h-1): future from t=0 to t=horizon
    # where h = horizon // horizon_skip
    h = horizon // horizon_skip
    gt_future = obs_tensor["image"][0, h : h * 2].cpu()
    input_history = obs_tensor["image"][0, :h].cpu()

    print(f"History frames: {h}, Future frames: {h}")
    print(f"Input history shape: {input_history.shape}, GT future shape: {gt_future.shape}")
    print(f"Predictions shape: {predictions.shape}")

    return {
        "predictions": predictions,  # [B, h, H, W, C] if decoded
        "ground_truth": gt_future,  # [h, H, W, C]
        "input_history": input_history,  # [h, H, W, C]
        "start_frame": start_frame,
        "horizon": horizon,
        "horizon_skip": horizon_skip,
        "num_frames": h,
    }


def run_episode_inference(
    model: Predictor,
    episode_data: dict,
    device: str = "cuda",
) -> dict:
    """
    Run predictor inference over the entire episode.

    At each valid timestep, provides h history frames and predicts h future frames.
    Collects the first predicted future frame at each step for a rolling comparison.

    Args:
        model: Predictor model
        episode_data: Episode data dictionary
        device: Device to run inference on

    Returns:
        Dictionary with per-frame predictions, ground truth, and metadata
    """
    config = model.config
    horizon = config.horizon
    horizon_skip = config.horizon_skip
    h = horizon // horizon_skip

    # Get observations
    observations = episode_data.get("observations", [])
    if not observations:
        observations = episode_data.get("observations_raw", [])
    if not observations:
        observations = episode_data.get("observations_processed", [])
    if not observations:
        raise ValueError("No observations found in episode data")
    
    # Get actions and states
    actions = episode_data.get("actions", None)
    if actions is not None:
        if isinstance(actions, list):
            actions = np.stack([a.cpu().numpy() if isinstance(a, torch.Tensor) else a for a in actions])
        if actions.ndim == 3:
            actions = actions[:, 0, :]  # (n_steps, action_dim)

    robot_states = episode_data.get("robot_states", None)

    # Extract and preprocess all images once
    print("Extracting and preprocessing all images...")
    all_images = extract_all_images(observations)
    n_frames = len(all_images)
    print(f"Total frames: {n_frames}, h={h}, horizon={horizon}, horizon_skip={horizon_skip}")

    # Valid start frames: need h history frames behind and optionally future GT
    # History indices: range(-horizon, 0, horizon_skip) relative to start_frame
    # So start_frame must be >= horizon
    first_valid = horizon
    last_valid = n_frames - 1
    print(f"Valid start frame range: [{first_valid}, {last_valid}]")

    all_pred = []  # All h predicted future frames per window
    all_gt = []  # Corresponding GT frames per window
    all_start_frames = []

    action_indices = list(range(0, horizon, horizon_skip))
    history_indices = list(range(-horizon, 0, horizon_skip))
    future_indices = list(range(0, horizon, horizon_skip))

    for t in trange(first_valid, last_valid + 1, horizon, desc="Running episode inference"):
        # Select h history frames
        hist_idx = [max(0, t + ri) for ri in history_indices]
        history_frames = np.stack([all_images[i] for i in hist_idx])
        obs_tensor = torch.from_numpy(history_frames).unsqueeze(0).to(device)  # [1, h, H, W, C]

        # Select actions
        actions_tensor = None
        action_mask = None
        if actions is not None:
            act_idx = [min(t + ri, len(actions) - 1) for ri in action_indices]
            selected_actions = actions[act_idx]
            actions_tensor = torch.from_numpy(selected_actions).float().unsqueeze(0).to(device)
            action_mask = torch.ones_like(actions_tensor, dtype=torch.bool)

        # Get state
        state_tensor = None
        state_mask = None
        if robot_states:
            state_tensor = preprocess_state(robot_states, start_frame=t)
            if state_tensor is not None:
                state_mask = torch.ones_like(state_tensor, dtype=torch.bool).to(device)
                state_tensor = state_tensor.to(device)

        # Run prediction
        with torch.inference_mode():
            predictions = model.predict_future(
                observation={"image": obs_tensor},
                actions=actions_tensor,
                state=state_tensor,
                action_mask=action_mask,
                state_mask=state_mask,
                decode_to_images=True,
            )

        # Collect all h predicted future frames [h, H, W, C]
        all_pred.append(predictions[0].cpu())

        # Collect corresponding h GT frames
        gt_idx = [min(t + fi, n_frames - 1) for fi in future_indices]
        all_gt.append(torch.from_numpy(np.stack([all_images[i] for i in gt_idx])))

        all_start_frames.append(t)

    all_pred = torch.cat(all_pred, dim=0)  # [N*h, H, W, C]
    all_gt = torch.cat(all_gt, dim=0)  # [N*h, H, W, C]

    print(f"Episode inference complete: {len(all_start_frames)} windows, {len(all_pred)} total frames")

    return {
        "pred_frames": all_pred,  # [N*h, H, W, C] in [-1, 1]
        "gt_frames": all_gt,  # [N*h, H, W, C] in [-1, 1]
        "start_frames": all_start_frames,
        "first_valid_frame": first_valid,
        "h": h,
        "horizon": horizon,
        "horizon_skip": horizon_skip,
    }


def save_episode_video(
    results: dict,
    output_path: str,
    fps: int = 10,
) -> None:
    """
    Save a side-by-side video of GT vs predicted frames over the full episode.

    Each prediction window produces h frames. All are shown sequentially.

    Args:
        results: Output from run_episode_inference
        output_path: Path to save the video
        fps: Frames per second
    """
    pred_frames = results["pred_frames"].numpy()  # [N*h, H, W, C]
    gt_frames = results["gt_frames"].numpy()  # [N*h, H, W, C]
    start_frames = results["start_frames"]
    h = results["h"]
    horizon_skip = results["horizon_skip"]

    def to_uint8(img):
        img_min, img_max = img.min(), img.max()
        if img_max - img_min > 1e-8:
            img = (img - img_min) / (img_max - img_min) * 255
        else:
            img = np.zeros_like(img)
        return img.clip(0, 255).astype(np.uint8)

    frames = []
    for i in range(len(pred_frames)):
        window_idx = i // h
        frame_in_window = i % h
        start_t = start_frames[window_idx]
        abs_frame = start_t + frame_in_window * horizon_skip

        gt_uint8 = to_uint8(gt_frames[i])
        pred_uint8 = to_uint8(pred_frames[i])

        combined = np.concatenate([gt_uint8, pred_uint8], axis=1)
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)

        w = gt_uint8.shape[1]
        cv2.putText(combined, f"GT (frame {abs_frame})", (10, 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(combined, f"Pred {frame_in_window+1}/{h}", (w + 10, 20),
                     cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1)
        frames.append(combined)

    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))
    for frame in frames:
        out.write(frame)
    out.release()
    print(f"Saved episode comparison video to {output_path} ({len(frames)} frames)")


def save_predictions_video(
    predictions: dict,
    output_path: str,
    fps: int = 10,
) -> None:
    """
    Save predictions and ground truth as a comparison video.

    Args:
        predictions: Dictionary with predictions and ground truth
        output_path: Path to save the video
        fps: Frames per second
    """
    pred_images = predictions["predictions"][0].numpy()  # [T, H, W, C]
    gt_images = predictions["ground_truth"].numpy()  # [T, H, W, C]
    input_images = predictions["input_history"].numpy()  # [T, H, W, C]

    # Convert from [-1, 1] to [0, 255] uint8
    def to_uint8(img):
        return ((img + 1) * 127.5).clip(0, 255).astype(np.uint8)

    # Create comparison frames (input | prediction | ground truth)
    frames = []

    # First show input history
    for i, img in enumerate(input_images):
        img_uint8 = to_uint8(img)
        # Create blank placeholders for pred and gt
        blank = np.zeros_like(img_uint8)
        combined = np.concatenate([img_uint8, blank, blank], axis=1)

        # Add labels
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        cv2.putText(combined, f"Input {i+1}", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(
            combined, "Prediction", (img_uint8.shape[1] + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1
        )
        cv2.putText(
            combined, "Ground Truth", (img_uint8.shape[1] * 2 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (128, 128, 128), 1
        )

        frames.append(combined)

    # Then show predictions vs ground truth
    for i, (pred, gt) in enumerate(zip(pred_images, gt_images)):
        pred_uint8 = to_uint8(pred)
        gt_uint8 = to_uint8(gt)

        # Use last input as reference
        input_uint8 = to_uint8(input_images[-1])

        combined = np.concatenate([input_uint8, pred_uint8, gt_uint8], axis=1)

        # Add labels
        combined = cv2.cvtColor(combined, cv2.COLOR_RGB2BGR)
        cv2.putText(combined, "Last Input", (10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        cv2.putText(
            combined, f"Pred {i+1}", (pred_uint8.shape[1] + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 255, 0), 1
        )
        cv2.putText(
            combined, f"GT {i+1}", (pred_uint8.shape[1] * 2 + 10, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1
        )

        frames.append(combined)

    # Write video
    height, width = frames[0].shape[:2]
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    out = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    for frame in frames:
        out.write(frame)

    out.release()
    print(f"Saved comparison video to {output_path}")


def main():
    parser = argparse.ArgumentParser(description="Run Predictor inference on episode data")
    parser.add_argument(
        "--episode_path",
        type=str,
        default="samples/episode_data.pt",
        help="Path to the saved episode data (.pt file)",
    )
    parser.add_argument(
        "--checkpoint_path",
        type=str,
        required=True,
        help="Path to the Predictor checkpoint",
    )
    parser.add_argument(
        "--output_path",
        type=str,
        default="samples/predictions.pt",
        help="Path to save predictions (.pt file)",
    )
    parser.add_argument(
        "--video_path",
        type=str,
        default=None,
        help="Path to save comparison video (optional)",
    )
    parser.add_argument(
        "--start_frame",
        type=int,
        default=None,
        help="Starting frame index. If not set, runs over the full episode.",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda",
        help="Device to run inference on",
    )
    parser.add_argument(
        "--decode_images",
        action="store_true",
        default=True,
        help="Decode predictions to images (default: True)",
    )
    parser.add_argument(
        "--fps",
        type=int,
        default=10,
        help="FPS for output video",
    )

    args = parser.parse_args()

    # Load episode data
    print(f"Loading episode data from {args.episode_path}")
    episode_data = torch.load(args.episode_path, weights_only=False)

    print(f"Episode: suite={episode_data.get('suite')}, task_id={episode_data.get('task_id')}")
    print(f"Task: {episode_data.get('task_description')}")
    print(f"Steps: {episode_data.get('n_steps')}")

    # Load model
    model = load_predictor(args.checkpoint_path, device=args.device)

    if args.start_frame is not None:
        # Single-frame inference
        predictions = run_inference(
            model=model,
            episode_data=episode_data,
            start_frame=args.start_frame,
            device=args.device,
            decode_to_images=args.decode_images,
        )

        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(predictions, output_path)
        print(f"Saved predictions to {output_path}")

        if args.video_path:
            video_path = Path(args.video_path)
            video_path.parent.mkdir(parents=True, exist_ok=True)
            save_predictions_video(predictions, str(video_path), fps=args.fps)

        print("\nInference Summary:")
        print(f"  Start frame: {args.start_frame}")
        print(f"  Horizon: {predictions['horizon']}")
        print(f"  Horizon skip: {predictions['horizon_skip']}")
        print(f"  Prediction shape: {predictions['predictions'].shape}")
    else:
        # Full episode inference
        results = run_episode_inference(
            model=model,
            episode_data=episode_data,
            device=args.device,
        )

        output_path = Path(args.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(results, output_path)
        print(f"Saved episode predictions to {output_path}")

        if args.video_path:
            video_path = Path(args.video_path)
            video_path.parent.mkdir(parents=True, exist_ok=True)
            save_episode_video(results, str(video_path), fps=args.fps)

        print("\nEpisode Inference Summary:")
        print(f"  Windows: {len(results['start_frames'])}")
        print(f"  Total frames: {len(results['pred_frames'])}")
        print(f"  Horizon: {results['horizon']}, h: {results['h']}")


if __name__ == "__main__":
    main()
