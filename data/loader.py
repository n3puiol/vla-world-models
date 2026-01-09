from dataclasses import dataclass
from typing import Dict, List

import torch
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


class LeRobotTransformed(torch.utils.data.Dataset):
    def __init__(self, dataset: LeRobotDataset, data_config: LeRobotDataConfig, norm_stats: NormStats | None):
        self.dataset = dataset
        self.data_config = data_config
        self.norm_stats = norm_stats

    def __len__(self) -> int:
        return len(self.dataset)

    def __getitem__(self, index: int) -> Observation:
        return Observation.from_dict(self.dataset[index], self.data_config.obs, self.norm_stats)


def create_lerobot_dataset(data_config: LeRobotDataConfig, action_horizon: int) -> torch.utils.data.Dataset:
    dataset_meta = LeRobotDatasetMetadata(data_config.repo_id)
    transforms_config = ImageTransformsConfig(
        enable=True,
        max_num_transforms=3,
        random_order=True,
    )
    horizon = range(action_horizon)
    image_transforms = ImageTransforms(transforms_config)
    delta_timestamps = {
        key: [t / dataset_meta.fps for t in horizon]
        for key in data_config.sequence_keys
    }
    dataset = LeRobotDataset(
        data_config.repo_id,
        image_transforms=image_transforms,
        delta_timestamps=delta_timestamps,
    )
    norm_stats = None
    if {"observation.state", "action"}.issubset(dataset_meta.features):
        norm_stats = NormStats.from_dataset(dataset)

    return LeRobotTransformed(dataset, data_config, norm_stats)


def observation_collate_fn(batch: List[Observation]) -> Dict[str, torch.Tensor]:
    """
    Collate function for batching Observation dataclass instances.

    Returns a dict with:
        - 'observation': Dict mapping view names to images [B*T, H, W, C]
        - 'actions': Action tensor [B, T, action_dim]
        - 'state': State tensor [B, state_dim]
    """
    # Stack images: [B, T, H, W, C] then flatten to [B*T, H, W, C]
    images = torch.stack([obs.image for obs in batch], dim=0)  # [B, T, H, W, C]
    # wrist_images = torch.stack([obs.wrist_image for obs in batch], dim=0)  # [B, T, H, W, C]

    b, t = images.shape[:2]
    images_flat = images.reshape(b * t, *images.shape[2:])  # [B*T, H, W, C]
    # wrist_images_flat = wrist_images.reshape(b * t, *wrist_images.shape[2:])  # [B*T, H, W, C]

    actions, state = None, None

    if batch[0].action is not None:
        # Stack actions: [B, T, action_dim]
        actions = torch.stack([obs.action for obs in batch], dim=0)  # [B, T, A]

    if batch[0].state is not None:
        # Stack state: [B, state_dim]
        state = torch.stack([obs.state for obs in batch], dim=0)  # [B, S]

    return {
        "observation": {
            "image": images_flat,
            # 'wrist_image': wrist_images_flat,
        },
        "actions": actions,
        "state": state,
    }


def create_data_loader(
        data_configs: list[LeRobotDataConfig],
        loader_config: DataLoaderConfig,
        action_horizon: int,
) -> torch.utils.data.DataLoader:
    """
    Create a DataLoader for the LeRobot dataset.

    Args:
        data_configs: List of configurations for the datasets
        loader_config: Configuration for the DataLoader
        action_horizon: Number of timesteps in action horizon

    Returns:
        DataLoader ready for training
    """
    datasets = []
    for data_config in data_configs:
        datasets.append(create_lerobot_dataset(data_config, action_horizon))

    dataset = torch.utils.data.ConcatDataset(datasets)

    return torch.utils.data.DataLoader(
        dataset,
        batch_size=loader_config.batch_size,
        shuffle=loader_config.shuffle,
        num_workers=loader_config.num_workers,
        pin_memory=loader_config.pin_memory,
        drop_last=loader_config.drop_last,
        collate_fn=observation_collate_fn,
    )
