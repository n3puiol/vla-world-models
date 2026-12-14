import logging
import random
from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F
import numpy as np

from .utils import LeRobotDataConfig, NormStats, Observation

logger = logging.getLogger(__name__)


@dataclass
class DataLoaderConfig:
    batch_size: int = 8
    num_workers: int = 4
    shuffle: bool = True
    pin_memory: bool = True
    drop_last: bool = True
    persistent_workers: bool = True  # Keep workers alive between epochs
    prefetch_factor: int = 4  # Prefetch more batches per worker


class LeRobotTransformed(torch.utils.data.Dataset):
    def __init__(
        self,
        dataset,
        data_config: LeRobotDataConfig,
        norm_stats: NormStats | None,
        num_future: int | None = None,
    ):
        self.dataset = dataset  # lerobot LeRobotDataset
        self.data_config = data_config
        self.norm_stats = norm_stats
        # Number of predicted frames at the end of the image sequence; used to
        # read the padding flags of the future frames (review 1.12)
        self.num_future = num_future

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Observation:
        for _ in range(10):
            try:
                return Observation.from_dict(
                    self.dataset[index], self.data_config.obs, self.norm_stats,
                    num_future=self.num_future,
                )
            except Exception as e:
                logger.warning(
                    f"Error processing index {index} in dataset {self.data_config.repo_id}: {e}. Retrying with a random index."
                )
                index = random.randint(0, len(self) - 1)
        raise RuntimeError(
            f"Failed to load a valid sample after 10 retries in dataset {self.data_config.repo_id}."
        )


def frame_offsets(
    horizon: int,
    horizon_skip: int,
    offsets: dict | None = None,
) -> dict[str, list[int]]:
    """History / future image offsets and action offsets in frames.

    offsets=None (or missing keys) gives the legacy layout: history
    range(-horizon, 0, skip), future and actions range(0, horizon, skip).
    """
    offsets = offsets or {}
    legacy = {
        "history": list(range(-horizon, 0, horizon_skip)),
        "future": list(range(0, horizon, horizon_skip)),
        "action": list(range(0, horizon, horizon_skip)),
    }
    return {k: [int(o) for o in (offsets.get(k) or v)] for k, v in legacy.items()}


def split_episodes(total_episodes: int, val_fraction: float, seed: int) -> tuple[list[int], list[int]]:
    """Seeded episode-level train/val split: (train episodes, val episodes)."""
    if val_fraction <= 0:
        return list(range(total_episodes)), []
    rng = np.random.default_rng(seed)
    perm = rng.permutation(total_episodes)
    n_val = max(1, int(round(total_episodes * val_fraction)))
    return sorted(int(e) for e in perm[n_val:]), sorted(int(e) for e in perm[:n_val])


def create_lerobot_dataset(
    data_config: LeRobotDataConfig,
    horizon: int,
    horizon_skip: int,
    video_backend: str | None = None,
    offsets: dict | None = None,
    augment: bool = True,
    episodes: list[int] | None = None,
    norm_override: dict | None = None,
    root: str | None = None,
) -> torch.utils.data.Dataset:
    """LeRobot dataset wrapped into Observation samples.

    Args:
        offsets: {"history", "future", "action"} frame offsets (None = legacy layout)
        augment: random image augmentation; training only, every eval path
            passes False (review 2.8)
        episodes: episode indices to load (train or val split)
        norm_override: {"action"|"state": {"min": [...], "max": [...]}} shared
            normalization box (review 1.7)
        root: local dataset directory (None = the lerobot hub cache for repo_id)
    """
    from lerobot.datasets import LeRobotDataset, LeRobotDatasetMetadata

    dataset_meta = LeRobotDatasetMetadata(data_config.repo_id, root=root)
    image_transforms = None
    if augment:
        # lerobot 0.7.1 has the transforms here, not in lerobot.datasets.transforms as in 0.4.3
        from lerobot.transforms import ImageTransforms, ImageTransformsConfig

        transforms_config = ImageTransformsConfig(
            enable=True,
            max_num_transforms=3,
            random_order=True,
        )
        image_transforms = ImageTransforms(transforms_config)

    offs = frame_offsets(horizon, horizon_skip, offsets)
    delta_timestamps = {
        data_config.image_key: [t / dataset_meta.fps for t in offs["history"] + offs["future"]],
    }
    # Secondary image keys: history only (conditioning, not predicted)
    for sec_key in data_config.secondary_image_keys:
        delta_timestamps[sec_key] = [t / dataset_meta.fps for t in offs["history"]]
    if data_config.action_key in dataset_meta.features:
        delta_timestamps[data_config.action_key] = [t / dataset_meta.fps for t in offs["action"]]

    dataset_kwargs = {}
    if video_backend is not None:
        dataset_kwargs["video_backend"] = video_backend
    if episodes is not None:
        dataset_kwargs["episodes"] = list(episodes)
    dataset = LeRobotDataset(
        data_config.repo_id,
        root=root,
        image_transforms=image_transforms,
        delta_timestamps=delta_timestamps,
        **dataset_kwargs,
    )
    norm_stats = NormStats.from_dataset(dataset, data_config.obs, override=norm_override)

    return LeRobotTransformed(dataset, data_config, norm_stats, num_future=len(offs["future"]))


def observation_collate_fn(batch: List[Observation]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching Observation dataclass instances.

    Pads actions and states to the max dimension in the batch so that
    datasets with different action_dim / state_dim can be mixed.

    Returns a dict with:
        - 'observation': Dict mapping view names to images [B, T, H, W, C]
        - 'actions': Action tensor [B, T, max_action_dim]
        - 'state': State tensor [B, max_state_dim]
        - 'action_mask': Bool tensor [B, T, max_action_dim] (True=real)
        - 'state_mask': Bool tensor [B, max_state_dim] (True=real)
    """
    images = torch.stack([obs.image for obs in batch], dim=0)  # [B, T, H, W, C]

    actions, state = None, None
    action_mask, state_mask = None, None

    # Check if ANY sample has actions/state (handles mixed ConcatDataset batches)
    has_actions = any(obs.action is not None for obs in batch)
    has_state = any(obs.state is not None for obs in batch)

    if has_actions:
        max_action_dim = max(
            obs.action.shape[-1] for obs in batch if obs.action is not None
        )
        T = next(obs.action.shape[0] for obs in batch if obs.action is not None)
        padded_actions = []
        padded_action_masks = []
        for obs in batch:
            if obs.action is not None:
                a = obs.action  # [T, a_i]
                am = obs.action_mask  # always set alongside action
                assert am is not None
                pad_size = max_action_dim - a.shape[-1]
                if pad_size > 0:
                    a = F.pad(a, (0, pad_size), value=0.0)
                    m = F.pad(am, (0, pad_size), value=False)
                else:
                    m = am
            else:
                a = torch.zeros(T, max_action_dim)
                m = torch.zeros(T, max_action_dim, dtype=torch.bool)
            padded_actions.append(a)
            padded_action_masks.append(m)
        actions = torch.stack(padded_actions, dim=0)
        action_mask = torch.stack(padded_action_masks, dim=0)

    if has_state:
        max_state_dim = max(
            obs.state.shape[-1] for obs in batch if obs.state is not None
        )
        padded_states = []
        padded_state_masks = []
        for obs in batch:
            if obs.state is not None:
                s = obs.state  # [s_i]
                sm = obs.state_mask  # always set alongside state
                assert sm is not None
                pad_size = max_state_dim - s.shape[-1]
                if pad_size > 0:
                    s = F.pad(s, (0, pad_size), value=0.0)
                    m = F.pad(sm, (0, pad_size), value=False)
                else:
                    m = sm
            else:
                s = torch.zeros(max_state_dim)
                m = torch.zeros(max_state_dim, dtype=torch.bool)
            padded_states.append(s)
            padded_state_masks.append(m)
        state = torch.stack(padded_states, dim=0)
        state_mask = torch.stack(padded_state_masks, dim=0)

    # Collate secondary images
    secondary_images = None
    has_secondary = any(obs.secondary_images is not None for obs in batch)
    if has_secondary:
        all_sec_keys = set()
        for obs in batch:
            if obs.secondary_images is not None:
                all_sec_keys.update(obs.secondary_images.keys())

        secondary_images = {}
        for sec_key in sorted(all_sec_keys):
            sec_list = []
            ref = next(
                o.secondary_images[sec_key]
                for o in batch
                if o.secondary_images is not None and sec_key in o.secondary_images
            )
            for obs in batch:
                if obs.secondary_images is not None and sec_key in obs.secondary_images:
                    sec_list.append(obs.secondary_images[sec_key])
                else:
                    sec_list.append(torch.zeros_like(ref))
            secondary_images[sec_key] = torch.stack(sec_list, dim=0)

    future_is_pad = None
    if any(obs.future_is_pad is not None for obs in batch):
        ref = next(obs.future_is_pad for obs in batch if obs.future_is_pad is not None)
        future_is_pad = torch.stack([
            obs.future_is_pad if obs.future_is_pad is not None else torch.zeros_like(ref)
            for obs in batch
        ])

    return {
        "observation": {
            "image": images,
        },
        "future_is_pad": future_is_pad,
        "secondary_images": secondary_images,
        "actions": actions,
        "state": state,
        "action_mask": action_mask,
        "state_mask": state_mask,
    }


def _seed_worker(worker_id: int) -> None:
    seed = torch.initial_seed() % 2**32
    np.random.seed(seed)
    random.seed(seed)


def create_data_loader(
    data_configs: list[LeRobotDataConfig],
    loader_config: DataLoaderConfig,
    horizon: int,
    horizon_skip: int,
    offsets: dict | None = None,
    augment: bool = True,
    episodes: dict[str, list[int]] | None = None,
    norm_overrides: dict[str, dict] | None = None,
    seed: int | None = None,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for the LeRobot dataset.

    Args:
        data_configs: List of configurations for the datasets
        loader_config: Configuration for the DataLoader
        horizon: Number of timesteps in horizon
        horizon_skip: Number of timesteps to skip in horizon
        offsets: frame offsets (see frame_offsets; None = legacy layout)
        augment: random image augmentation (training only)
        episodes: per repo_id, the episode indices to load (None = all)
        norm_overrides: per repo_id, a normalization override (see create_lerobot_dataset)
        seed: seeds the shuffling generator and the workers

    Returns:
        DataLoader ready for training
    """
    datasets = []
    for data_config in data_configs:
        datasets.append(create_lerobot_dataset(
            data_config, horizon, horizon_skip,
            offsets=offsets, augment=augment,
            episodes=(episodes or {}).get(data_config.repo_id),
            norm_override=(norm_overrides or {}).get(data_config.repo_id),
        ))

    dataset = torch.utils.data.ConcatDataset(datasets)

    generator = None
    if seed is not None:
        generator = torch.Generator()
        generator.manual_seed(seed)

    # persistent_workers and prefetch_factor require num_workers > 0
    use_persistent = loader_config.persistent_workers and loader_config.num_workers > 0
    prefetch = loader_config.prefetch_factor if loader_config.num_workers > 0 else None

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=loader_config.batch_size,
        shuffle=loader_config.shuffle,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        drop_last=loader_config.drop_last,
        collate_fn=observation_collate_fn,
        persistent_workers=use_persistent,
        prefetch_factor=prefetch,
        generator=generator,
        worker_init_fn=_seed_worker if seed is not None else None,
    )


def eval_dataset_kwargs(model, repo_id: str, split: str = "val") -> dict:
    """create_lerobot_dataset kwargs for evaluating a loaded Predictor.

    - frame offsets from the model config (legacy layout for old checkpoints)
    - augmentation off (review 2.8)
    - the held-out episodes recorded in the checkpoint when split="val"
      (old checkpoints have no split: every episode was trained on)
    - the normalization override used in training, if the checkpoint stores one
    """
    config = model.config
    info = getattr(model, "checkpoint_info", None) or {}
    kwargs: dict = {
        "offsets": {
            "history": config.history_offsets,
            "future": config.future_offsets,
            "action": config.action_offsets,
        },
        "augment": False,
    }
    split_info = (info.get("data_split") or {}).get(repo_id)
    if split == "val":
        if split_info and split_info.get("val"):
            kwargs["episodes"] = split_info["val"]
        else:
            logger.warning(
                "Checkpoint has no held-out episodes for %s: evaluating on training data", repo_id
            )
    per_ds = ((info.get("norm_stats") or {}).get("per_dataset") or {}).get(repo_id)
    if per_ds and per_ds.get("override"):
        kwargs["norm_override"] = per_ds["override"]
    return kwargs
