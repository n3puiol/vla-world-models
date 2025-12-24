import logging
from pathlib import Path
from typing import Dict, Optional
import dataclasses

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.cuda.amp import autocast, GradScaler
import wandb
from tqdm import tqdm

from models.predictor import Predictor, PredictorConfig
from data.loader import create_data_loader, DataLoaderConfig
from data.utils import LeRobotDataConfig, ObservationMapping


def init_logging():
    """Custom logging format for better readability."""
    level_mapping = {
        "DEBUG": "D",
        "INFO": "I",
        "WARNING": "W",
        "ERROR": "E",
        "CRITICAL": "C",
    }

    class CustomFormatter(logging.Formatter):
        def format(self, record):
            record.levelname = level_mapping.get(record.levelname, record.levelname)
            return super().format(record)

    formatter = CustomFormatter(
        fmt="%(asctime)s.%(msecs)03d [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    logger = logging.getLogger()
    logger.setLevel(logging.INFO)
    if logger.handlers:
        logger.handlers[0].setFormatter(formatter)
    else:
        handler = logging.StreamHandler()
        handler.setFormatter(formatter)
        logger.addHandler(handler)


@dataclasses.dataclass
class TrainingConfig:
    """Configuration for training."""
    # Model config
    model_config: PredictorConfig = dataclasses.field(default_factory=PredictorConfig)

    # Training hyperparameters
    batch_size: int = 8
    learning_rate: float = 1e-4
    num_train_steps: int = 100000
    warmup_steps: int = 1000
    weight_decay: float = 0.01
    gradient_clip: float = 1.0
    use_amp: bool = True  # Automatic mixed precision

    # EMA config
    ema_decay: Optional[float] = 0.999

    # Logging and checkpointing
    log_interval: int = 100
    save_interval: int = 5000
    eval_interval: int = 1000
    checkpoint_dir: str = "checkpoints"
    exp_name: str = "predictor"
    project_name: str = "predictor"

    # WandB
    wandb_enabled: bool = True

    # Resume
    resume: bool = False
    resume_checkpoint: Optional[str] = None

    # Optimizer
    optimizer_type: str = "adamw"
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_eps: float = 1e-8

    # Scheduler
    lr_schedule: str = "cosine"  # "cosine" or "constant"
    min_lr: float = 1e-6

    # Device
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
    num_workers: int = 4


class EMA:
    """Exponential Moving Average for model parameters."""

    def __init__(self, model: nn.Module, decay: float = 0.999):
        self.model = model
        self.decay = decay
        self.shadow = {}
        self.backup = {}

        for name, param in model.named_parameters():
            if param.requires_grad:
                self.shadow[name] = param.data.clone()

    @torch.no_grad()
    def update(self):
        """Update EMA parameters."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.shadow[name] -= (1 - self.decay) * (self.shadow[name] - param.data)

    def apply_shadow(self):
        """Apply EMA parameters to model."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                self.backup[name] = param.data.clone()
                param.data.copy_(self.shadow[name])

    def restore(self):
        """Restore original parameters."""
        for name, param in self.model.named_parameters():
            if param.requires_grad:
                param.data.copy_(self.backup[name])
        self.backup = {}


class Trainer:
    """Trainer for Pi0 Predictor."""

    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)

        # Initialize model
        self.model = Predictor(config.model_config).to(self.device)

        # Initialize optimizer
        trainable_params = self.model.get_trainable_parameters()
        if config.optimizer_type == "adamw":
            self.optimizer = optim.AdamW(
                trainable_params,
                lr=config.learning_rate,
                betas=(config.adam_beta1, config.adam_beta2),
                eps=config.adam_eps,
                weight_decay=config.weight_decay,
            )
        else:
            raise ValueError(f"Unknown optimizer: {config.optimizer_type}")

        # Initialize scheduler
        if config.lr_schedule == "cosine":
            self.scheduler = optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=config.num_train_steps - config.warmup_steps,
                eta_min=config.min_lr,
            )
        else:
            self.scheduler = None

        # Initialize EMA
        self.ema = EMA(self.model, decay=config.ema_decay) if config.ema_decay else None

        # Initialize gradient scaler for mixed precision
        self.scaler = GradScaler() if config.use_amp else None

        # Training state
        self.step = 0
        self.epoch = 0

        # Setup checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir) / config.exp_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, step: int, is_best: bool = False):
        """Save training checkpoint."""
        checkpoint = {
            'step': step,
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': dataclasses.asdict(self.config),
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if self.ema is not None:
            checkpoint['ema_shadow'] = self.ema.shadow

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        # Save regular checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{step}.pt"
        torch.save(checkpoint, checkpoint_path)
        logging.info(f"Saved checkpoint to {checkpoint_path}")

        # Save best checkpoint
        if is_best:
            best_path = self.checkpoint_dir / "checkpoint_best.pt"
            torch.save(checkpoint, best_path)
            logging.info(f"Saved best checkpoint to {best_path}")

        # Save latest checkpoint
        latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        torch.save(checkpoint, latest_path)

    def load_checkpoint(self, checkpoint_path: str):
        """Load training checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.step = checkpoint['step']
        self.epoch = checkpoint['epoch']

        if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
            self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

        if self.ema is not None and 'ema_shadow' in checkpoint:
            self.ema.shadow = checkpoint['ema_shadow']

        if self.scaler is not None and 'scaler_state_dict' in checkpoint:
            self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

        logging.info(f"Loaded checkpoint from {checkpoint_path} (step {self.step})")

    def get_lr(self) -> float:
        """Get current learning rate with warmup."""
        if self.step < self.config.warmup_steps:
            return self.config.learning_rate * self.step / self.config.warmup_steps
        return self.optimizer.param_groups[0]['lr']

    def train_step(
        self,
        observation: Dict[str, torch.Tensor],
        actions: torch.Tensor,
    ) -> Dict[str, float]:
        """Single training step."""
        self.model.train()

        # Apply warmup
        if self.step < self.config.warmup_steps:
            lr = self.get_lr()
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        # Forward pass with mixed precision
        if self.config.use_amp:
            with autocast():
                loss = self.model.compute_loss(observation, actions, train=True)
        else:
            loss = self.model.compute_loss(observation, actions, train=True)

        # Backward pass
        self.optimizer.zero_grad()
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
            if self.config.gradient_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(
                    self.model.get_trainable_parameters(),
                    self.config.gradient_clip
                )
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.config.gradient_clip > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.get_trainable_parameters(),
                    self.config.gradient_clip
                )
            self.optimizer.step()

        # Update EMA
        if self.ema is not None:
            self.ema.update()

        # Update scheduler
        if self.scheduler is not None and self.step >= self.config.warmup_steps:
            self.scheduler.step()

        # Compute metrics
        metrics = {
            'loss': loss.item(),
            'lr': self.get_lr(),
        }

        # Compute gradient norm
        total_norm = 0.0
        for p in self.model.get_trainable_parameters():
            if p.grad is not None:
                param_norm = p.grad.data.norm(2)
                total_norm += param_norm.item() ** 2
        total_norm = total_norm ** 0.5
        metrics['grad_norm'] = total_norm

        self.step += 1

        return metrics

    def train(self, train_loader: DataLoader):
        """Main training loop."""
        logging.info(f"Starting training from step {self.step}")

        # Initialize WandB
        if self.config.wandb_enabled and self.step == 0:
            wandb.init(
                project=self.config.project_name,
                name=self.config.exp_name,
                config=dataclasses.asdict(self.config),
            )
            # Save wandb ID
            (self.checkpoint_dir / "wandb_id.txt").write_text(wandb.run.id)

        pbar = tqdm(
            total=self.config.num_train_steps,
            initial=self.step,
            desc="Training",
        )

        accumulated_metrics = {}
        while self.step < self.config.num_train_steps:
            for batch in train_loader:
                # Move batch to device
                observation = {k: v.to(self.device) for k, v in batch['observation'].items()}
                actions = batch['actions'].to(self.device)

                # Training step
                metrics = self.train_step(observation, actions)

                # Accumulate metrics
                for k, v in metrics.items():
                    if k not in accumulated_metrics:
                        accumulated_metrics[k] = []
                    accumulated_metrics[k].append(v)

                # Logging
                if self.step % self.config.log_interval == 0:
                    avg_metrics = {
                        k: sum(v) / len(v) for k, v in accumulated_metrics.items()
                    }
                    log_str = ", ".join(f"{k}={v:.4f}" for k, v in avg_metrics.items())
                    pbar.write(f"Step {self.step}: {log_str}")

                    if self.config.wandb_enabled:
                        wandb.log(avg_metrics, step=self.step)

                    accumulated_metrics = {}

                # Checkpointing
                if self.step % self.config.save_interval == 0 and self.step > 0:
                    self.save_checkpoint(self.step)

                # Update progress bar
                pbar.update(1)

                if self.step >= self.config.num_train_steps:
                    break

            self.epoch += 1

        # Final checkpoint
        self.save_checkpoint(self.step, is_best=True)
        logging.info("Training completed!")
        pbar.close()


def main():
    """Main entry point."""
    init_logging()

    # Data configurations
    viola_data_config = LeRobotDataConfig(
        repo_id="IPEC-COMMUNITY/viola_lerobot",
        sequence_keys=["action", "observation.images.agentview_rgb", "observation.images.eye_in_hand_rgb"],
        norm_stats_dir="./assets/IPEC-COMMUNITY/viola_lerobot",
        obs=ObservationMapping(
            image="observation.images.agentview_rgb",
            wrist_image="observation.images.eye_in_hand_rgb",
        )
    )
    hydra_data_config = LeRobotDataConfig(
        repo_id="IPEC-COMMUNITY/stanford_hydra_dataset_lerobot",
        sequence_keys=["action", "observation.images.image", "observation.images.wrist_image"],
        norm_stats_dir="./assets/IPEC-COMMUNITY/stanford_hydra_dataset_lerobot",
        obs=ObservationMapping()
    )

    # Model horizon = history_len + future_len
    history_len = 5
    future_len = 5
    action_horizon = history_len + future_len

    # Create training config
    config = TrainingConfig(
        model_config=PredictorConfig(
            in_channel=4,
            hidden_size=1024,
            num_heads=16,
            num_layers=24,
            video_depth=12,
            horizon=future_len,
            history_len=history_len,
            num_denoise_steps=12,
            num_cross_view_layers=2,
        ),
        batch_size=8,
        learning_rate=1e-4,
        num_train_steps=100000,
        exp_name="predictor_pytorch",
    )

    # DataLoader configuration
    loader_config = DataLoaderConfig(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=True,
        pin_memory=True,
        drop_last=True,
    )

    # Create data loader
    data_configs = [viola_data_config, hydra_data_config]
    train_loader = create_data_loader(data_configs, loader_config, action_horizon)
    logging.info(f"Created data loader with {len(train_loader.dataset)} samples")

    # Create trainer
    trainer = Trainer(config)

    # Resume if needed
    if config.resume and config.resume_checkpoint:
        trainer.load_checkpoint(config.resume_checkpoint)

    # Start training
    trainer.train(train_loader)


if __name__ == "__main__":
    main()
