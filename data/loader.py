from dataclasses import dataclass
from typing import Dict, List

import torch
import torch.nn.functional as F
from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata, LeRobotDataset
from lerobot.datasets.transforms import ImageTransformsConfig, ImageTransforms

from .utils import LeRobotDataConfig, Observation, NormStats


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
    def __init__(self, dataset: LeRobotDataset, data_config: LeRobotDataConfig, norm_stats: NormStats | None):
        self.dataset = dataset
        self.data_config = data_config
        self.norm_stats = norm_stats

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Observation:
        try:
            return Observation.from_dict(self.dataset[index], self.data_config.obs, self.norm_stats)
        except Exception as e:
            raise RuntimeError(f"Error processing index {index} in dataset {self.data_config.repo_id}.") from e


def create_lerobot_dataset(data_config: LeRobotDataConfig, horizon: int, horizon_skip: int) -> torch.utils.data.Dataset:
    dataset_meta = LeRobotDatasetMetadata(data_config.repo_id)
    transforms_config = ImageTransformsConfig(
        enable=True,
        max_num_transforms=3,
        random_order=True,
    )
    image_transforms = ImageTransforms(transforms_config)

    delta_timestamps = {
        data_config.action_key: [t / dataset_meta.fps for t in range(0, horizon, horizon_skip)],
        data_config.image_key: [t / dataset_meta.fps for t in range(-horizon, horizon, horizon_skip)],
    }
    dataset = LeRobotDataset(
        data_config.repo_id,
        image_transforms=image_transforms,
        delta_timestamps=delta_timestamps,
    )
    norm_stats = None
    if {data_config.obs.state, data_config.obs.action}.issubset(dataset_meta.features):
        norm_stats = NormStats.from_dataset(dataset, data_config.obs)

    return LeRobotTransformed(dataset, data_config, norm_stats)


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

    if batch[0].action is not None:
        max_action_dim = max(obs.action.shape[-1] for obs in batch)
        padded_actions = []
        padded_action_masks = []
        for obs in batch:
            a = obs.action  # [T, a_i]
            pad_size = max_action_dim - a.shape[-1]
            if pad_size > 0:
                a = F.pad(a, (0, pad_size), value=0.0)
                m = F.pad(obs.action_mask, (0, pad_size), value=False)
            else:
                m = obs.action_mask
            padded_actions.append(a)
            padded_action_masks.append(m)
        actions = torch.stack(padded_actions, dim=0)
        action_mask = torch.stack(padded_action_masks, dim=0)

    if batch[0].state is not None:
        max_state_dim = max(obs.state.shape[-1] for obs in batch)
        padded_states = []
        padded_state_masks = []
        for obs in batch:
            s = obs.state  # [s_i]
            pad_size = max_state_dim - s.shape[-1]
            if pad_size > 0:
                s = F.pad(s, (0, pad_size), value=0.0)
                m = F.pad(obs.state_mask, (0, pad_size), value=False)
            else:
                m = obs.state_mask
            padded_states.append(s)
            padded_state_masks.append(m)
        state = torch.stack(padded_states, dim=0)
        state_mask = torch.stack(padded_state_masks, dim=0)

    return {
        "observation": {
            "image": images,
        },
        "actions": actions,
        "state": state,
        "action_mask": action_mask,
        "state_mask": state_mask,
    }


def create_data_loader(
        data_configs: list[LeRobotDataConfig],
        loader_config: DataLoaderConfig,
        horizon: int,
        horizon_skip: int,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for the LeRobot dataset.

    Args:
        data_configs: List of configurations for the datasets
        loader_config: Configuration for the DataLoader
        horizon: Number of timesteps in horizon
        horizon_skip: Number of timesteps to skip in horizon

    Returns:
        DataLoader ready for training
    """
    datasets = []
    for data_config in data_configs:
        datasets.append(create_lerobot_dataset(data_config, horizon, horizon_skip))

    dataset = torch.utils.data.ConcatDataset(datasets)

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
    )
