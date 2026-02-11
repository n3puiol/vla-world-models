import io
import logging
from pathlib import Path
from typing import Dict, Optional
import dataclasses

import hydra
from omegaconf import DictConfig, OmegaConf
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torch.amp import autocast, GradScaler
import wandb
from tqdm import tqdm

from models.predictor import Predictor
from models import PredictorConfig
from data import create_data_loader, DataLoaderConfig, LeRobotDataConfig

# Enable cuDNN benchmark for faster training with consistent input sizes
torch.backends.cudnn.benchmark = True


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
    amp_dtype: str = "bfloat16"  # "bfloat16" (recommended) or "float16"
    gradient_accumulation_steps: int = 1  # Accumulate gradients for larger effective batch
    use_compile: bool = True  # Use torch.compile() for faster training

    # EMA config (disabled by default to save VRAM)
    ema_decay: Optional[float] = None

    # Logging and checkpointing
    log_interval: int = 100
    save_interval: int = 5000
    eval_interval: int = 1000
    checkpoint_dir: str = "checkpoints"
    exp_name: str = "predictor"
    project_name: str = "predictor"

    # WandB
    wandb_enabled: bool = True
    log_sanity_check_images: bool = False

    # Resume
    resume: bool = False
    resume_checkpoint: Optional[str] = None
    reset_step: bool = False  # Reset step counter when resuming (for fine-tuning)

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
    def __init__(self, config: TrainingConfig):
        self.config = config
        self.device = torch.device(config.device)

        # Initialize model
        self.model = Predictor(config.model_config).to(self.device)

        # Compile model for faster training (PyTorch 2.0+)
        if config.use_compile and torch.cuda.is_available():
            logging.info("Compiling model with torch.compile()...")
            self.model = torch.compile(self.model, mode="reduce-overhead")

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
        self.amp_dtype = torch.bfloat16 if config.amp_dtype == "bfloat16" else torch.float16

        # Training state
        self.step = 0
        self.epoch = 0
        self.best_loss = float('inf')
        self.best_step = None

        # Setup checkpoint directory
        self.checkpoint_dir = Path(config.checkpoint_dir) / config.exp_name
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, step: int, loss: float = None):
        """Save training checkpoint. If loss is better than previous best, delete old best."""
        checkpoint = {
            'step': step,
            'epoch': self.epoch,
            'model_state_dict': self.model.state_dict(),
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': dataclasses.asdict(self.config),
            'best_loss': self.best_loss,
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        if self.ema is not None:
            checkpoint['ema_shadow'] = self.ema.shadow

        if self.scaler is not None:
            checkpoint['scaler_state_dict'] = self.scaler.state_dict()

        # Check if this is the best checkpoint
        is_best = loss is not None and loss < self.best_loss
        if is_best:
            # Delete previous best checkpoint if it exists
            if self.best_step is not None:
                old_best_path = self.checkpoint_dir / f"checkpoint_{self.best_step}.pt"
                if old_best_path.exists():
                    old_best_path.unlink()
                    logging.info(f"Deleted previous best checkpoint: {old_best_path}")

            # Update best tracking
            self.best_loss = loss
            self.best_step = step
            checkpoint['best_loss'] = self.best_loss

        # Save checkpoint
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{step}.pt"

        # Use PyTorch's buffer protocol to avoid direct file handle issues
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        # torch.save(checkpoint, checkpoint_path)
        buffer.seek(0)

        # Write in chunks to avoid "file write failed"
        with open(checkpoint_path, 'wb') as f:
            f.write(buffer.getvalue())

        logging.info(f"Saved checkpoint to {checkpoint_path}" + (f" (new best: {loss:.4f})" if is_best else ""))

        # Create latest checkpoint as symlink instead of duplicate save
        latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        if latest_path.exists() or latest_path.is_symlink():
            latest_path.unlink()
        latest_path.symlink_to(checkpoint_path.name)

    def load_checkpoint(self, checkpoint_path: str, reset_step: bool = False):
        """Load training checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
            reset_step: If True, reset step/epoch counters and optimizer/scheduler state
                       (useful for fine-tuning on a different dataset).
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device)

        self.model.load_state_dict(checkpoint['model_state_dict'])

        if reset_step:
            # For fine-tuning: only load model weights, reset everything else
            self.step = 0
            self.epoch = 0
            logging.info(f"Loaded model weights from {checkpoint_path} (reset step to 0 for fine-tuning)")
        else:
            # Normal resume: restore full training state
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.step = checkpoint['step']
            self.epoch = checkpoint['epoch']

            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            if self.scaler is not None and 'scaler_state_dict' in checkpoint:
                self.scaler.load_state_dict(checkpoint['scaler_state_dict'])

            logging.info(f"Loaded checkpoint from {checkpoint_path} (step {self.step})")

        # Always load EMA if available (contains model weight averages)
        if self.ema is not None and 'ema_shadow' in checkpoint:
            self.ema.shadow = checkpoint['ema_shadow']

    def get_lr(self) -> float:
        """Get current learning rate with warmup."""
        if self.step < self.config.warmup_steps:
            return self.config.learning_rate * self.step / self.config.warmup_steps
        return self.optimizer.param_groups[0]['lr']

    def train_step(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor = None,
            state: torch.Tensor = None,
            action_mask: torch.Tensor = None,
            state_mask: torch.Tensor = None,
            is_accumulating: bool = False,
    ) -> Dict[str, float]:
        """Single training step with gradient accumulation support.

        Args:
            observation: Input observations
            actions: Action tensor
            state: State tensor
            action_mask: Bool mask for variable-dim actions
            state_mask: Bool mask for variable-dim state
            is_accumulating: If True, accumulate gradients without stepping optimizer
        """
        self.model.train()
        accum_steps = self.config.gradient_accumulation_steps

        # Apply warmup
        if self.step < self.config.warmup_steps:
            lr = self.get_lr()
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        # Forward pass with mixed precision
        if self.config.use_amp:
            with autocast(device_type=self.config.device, dtype=self.amp_dtype):
                loss_dict = self.model.compute_loss(
                    observation, actions, state=state,
                    action_mask=action_mask, state_mask=state_mask,
                )
        else:
            loss_dict = self.model.compute_loss(
                observation, actions, state=state,
                action_mask=action_mask, state_mask=state_mask,
            )

        # Extract total loss and scale for gradient accumulation
        loss = loss_dict["loss"] / accum_steps

        # Backward pass (accumulate gradients)
        if self.scaler is not None:
            self.scaler.scale(loss).backward()
        else:
            loss.backward()

        metrics = {
            'loss': loss_dict["loss"].item(),  # Log unscaled loss
            'lr': self.get_lr(),
        }

        # Only step optimizer when not accumulating (end of accumulation cycle)
        if not is_accumulating:
            if self.scaler is not None:
                if self.config.gradient_clip > 0:
                    self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(
                        self.model.get_trainable_parameters(),
                        self.config.gradient_clip
                    )
                self.scaler.step(self.optimizer)
                self.scaler.update()
            else:
                if self.config.gradient_clip > 0:
                    torch.nn.utils.clip_grad_norm_(
                        self.model.get_trainable_parameters(),
                        self.config.gradient_clip
                    )
                self.optimizer.step()

            # Zero gradients after optimizer step
            self.optimizer.zero_grad()

            # Update EMA
            if self.ema is not None:
                self.ema.update()

            # Update scheduler
            if self.scheduler is not None and self.step >= self.config.warmup_steps:
                self.scheduler.step()

            # Compute gradient norm and parameter norm (only when stepping)
            grad_norm = 0.0
            param_norm = 0.0
            for p in self.model.get_trainable_parameters():
                param_norm += p.data.norm(2).item() ** 2
                if p.grad is not None:
                    grad_norm += p.grad.data.norm(2).item() ** 2
            metrics['grad_norm'] = grad_norm ** 0.5
            metrics['param_norm'] = param_norm ** 0.5

            self.step += 1

        return metrics

    @torch.no_grad()
    def _log_predictions(
            self,
            observation: Dict[str, torch.Tensor],
            actions: torch.Tensor,
            state: torch.Tensor,
            step: int,
            action_mask: torch.Tensor = None,
            state_mask: torch.Tensor = None,
    ) -> None:
        """Log predicted future images to wandb."""
        self.model.eval()

        # Predict future frames
        predicted_images = self.model.predict_future(
            observation,
            actions,
            state=state,
            action_mask=action_mask,
            state_mask=state_mask,
            decode_to_images=True,
        )

        # predicted_images shape: (B, horizon, H, W, C)
        predicted_images = predicted_images.cpu().numpy()

        images_to_log = []

        # Log predicted future frames from first example (concatenated horizontally)
        horizon_frames = predicted_images[0]  # (horizon, H, W, C)
        
        # Convert from [-1, 1] to [0, 255] uint8
        horizon_frames = ((horizon_frames + 1) * 127.5).clip(0, 255).astype(np.uint8)
        concat_frames = np.concatenate(
            [horizon_frames[t] for t in range(horizon_frames.shape[0])], axis=1
        )
        images_to_log.append(
            wandb.Image(concat_frames, caption=f"Step {step}: Predicted future frames")
        )

        # Log input camera views from first example
        input_views = []
        for view_name, view_tensor in observation.items():
            for view in view_tensor[0][len(horizon_frames):]:
                view_img = view.cpu().numpy()
                # Convert from [-1, 1] to [0, 255] uint8
                view_img = ((view_img + 1) * 127.5).clip(0, 255).astype(np.uint8)
                input_views.append(view_img)
        concat_input = np.concatenate(input_views, axis=1)
        images_to_log.append(
            wandb.Image(concat_input, caption=f"Step {step}: Ground Truth")
        )

        wandb.log({"predicted_future_images": images_to_log}, step=step)

        self.model.train()

    def train(self, train_loader: DataLoader):
        """Main training loop."""
        logging.info(f"Starting training from step {self.step}")

        # Initialize WandB
        if self.config.wandb_enabled:
            wandb_id_file = self.checkpoint_dir / "wandb_id.txt"
            if self.step == 0:
                # New run
                wandb.init(
                    project=self.config.project_name,
                    name=self.config.exp_name,
                    config=dataclasses.asdict(self.config),
                )
                wandb_id_file.write_text(wandb.run.id)

                # Sanity check: log images from first batch
                if self.config.log_sanity_check_images:
                    first_batch = next(iter(train_loader))
                    obs = first_batch['observation']
                    # Images are [B*T, H, W, C] in range [-1, 1]
                    num_samples = min(5, obs['image'].shape[0])
                    images_to_log = []
                    for i in range(num_samples):
                        # Concatenate all camera views horizontally
                        views = [obs[key][i].numpy() for key in obs.keys()]
                        concat_img = np.concatenate(views, axis=1)
                        # Convert from [-1, 1] to [0, 255] uint8
                        concat_img = ((concat_img + 1) * 127.5).clip(0, 255).astype(np.uint8)
                        images_to_log.append(wandb.Image(concat_img))
                    wandb.log({"camera_views": images_to_log}, step=0)
                    logging.info(f"Logged {num_samples} sanity check images to wandb")
            elif wandb_id_file.exists():
                # Resume existing run
                wandb_id = wandb_id_file.read_text().strip()
                wandb.init(
                    project=self.config.project_name,
                    id=wandb_id,
                    resume="must",
                    config=dataclasses.asdict(self.config),
                )
                logging.info(f"Resumed wandb run: {wandb_id}")
            else:
                # Resuming but no wandb ID found - start new run
                wandb.init(
                    project=self.config.project_name,
                    name=self.config.exp_name,
                    config=dataclasses.asdict(self.config),
                )
                wandb_id_file.write_text(wandb.run.id)
                logging.info(f"Started new wandb run (no previous ID found): {wandb.run.id}")

        pbar = tqdm(
            total=self.config.num_train_steps,
            initial=self.step,
            desc="Training",
        )

        accum_steps = self.config.gradient_accumulation_steps
        accumulated_metrics = {}
        accum_count = 0  # Track position in accumulation cycle

        # Zero gradients at start
        self.optimizer.zero_grad()

        while self.step < self.config.num_train_steps:
            for batch in train_loader:
                # Move batch to device
                observation = {k: v.to(self.device) for k, v in batch["observation"].items()}
                actions = batch["actions"].to(self.device) if batch["actions"] is not None else None
                state = batch["state"].to(self.device) if batch["state"] is not None else None
                action_mask = batch["action_mask"].to(self.device) if batch.get("action_mask") is not None else None
                state_mask = batch["state_mask"].to(self.device) if batch.get("state_mask") is not None else None

                accum_count += 1
                is_accumulating = accum_count < accum_steps

                # Training step
                metrics = self.train_step(
                    observation, actions=actions, state=state,
                    action_mask=action_mask, state_mask=state_mask,
                    is_accumulating=is_accumulating,
                )

                # Accumulate metrics
                for k, v in metrics.items():
                    if k not in accumulated_metrics:
                        accumulated_metrics[k] = []
                    accumulated_metrics[k].append(v)

                # Reset accumulation counter after optimizer step
                if not is_accumulating:
                    accum_count = 0

                    # Logging (only on optimizer steps)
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
                        avg_loss = sum(accumulated_metrics.get('loss', [metrics['loss']])) / max(len(accumulated_metrics.get('loss', [1])), 1)
                        self.save_checkpoint(self.step, loss=avg_loss)

                    # Log predicted future images
                    if self.config.wandb_enabled and self.step % self.config.eval_interval == 0 and self.step > 0:
                        self._log_predictions(observation, actions, state, self.step,
                                              action_mask=action_mask, state_mask=state_mask)

                    # Update progress bar (only on optimizer steps)
                    pbar.update(1)

                if self.step >= self.config.num_train_steps:
                    break

            self.epoch += 1

        # Final checkpoint (use best_loss to ensure it's saved)
        self.save_checkpoint(self.step, loss=self.best_loss)
        logging.info("Training completed!")
        pbar.close()


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main entry point."""
    init_logging()

    # Log the config
    logging.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    horizon = cfg.horizon
    horizon_skip = cfg.horizon_skip

    # Create data configurations from hydra config (supports multiple datasets)
    data_configs = []
    for ds_cfg in cfg.datasets:
        data_config = LeRobotDataConfig(
            repo_id=ds_cfg.repo_id,
            sequence_keys=list(ds_cfg.sequence_keys),
            image_key=ds_cfg.get('image_key', 'observation.images.image'),
            action_key=ds_cfg.get('action_key', 'action'),
            state_key=ds_cfg.get('state_key', 'observation.state'),
            task_key=ds_cfg.get('task_key', 'task'),
        )
        data_configs.append(data_config)
        logging.info(f"Added dataset: {ds_cfg.repo_id}")

    # Create model config from hydra config
    model_config = PredictorConfig(
        image_channels=cfg.model.get("image_channels", 4),
        video_channels=cfg.model.get("video_channels", 1024),
        hidden_size=cfg.model.hidden_size,
        num_heads=cfg.model.num_heads,
        num_layers=cfg.model.num_layers,
        horizon=horizon,
        horizon_skip=horizon_skip,
        num_denoise_steps=cfg.model.num_denoise_steps,
        vae_repo=cfg.model.vae_repo,
        vjepa_repo=cfg.model.vjepa_repo,
        state_dim=cfg.model.get("state_dim", 8),  # Robot state dimension
        action_dim=cfg.model.get("action_dim", 7),
        max_action_dim=cfg.model.get("max_action_dim", 32),
        max_state_dim=cfg.model.get("max_state_dim", 32),
        use_scalar_tokenizer=cfg.model.get("use_scalar_tokenizer", True),
    )

    # Create training config from hydra config
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config = TrainingConfig(
        model_config=model_config,
        batch_size=cfg.training.batch_size,
        learning_rate=cfg.training.learning_rate,
        num_train_steps=cfg.training.num_train_steps,
        warmup_steps=cfg.training.warmup_steps,
        weight_decay=cfg.training.weight_decay,
        gradient_clip=cfg.training.gradient_clip,
        use_amp=cfg.training.use_amp,
        amp_dtype=cfg.training.get('amp_dtype', 'bfloat16'),
        ema_decay=cfg.training.get('ema_decay', None),
        log_interval=cfg.training.log_interval,
        save_interval=cfg.training.save_interval,
        eval_interval=cfg.training.eval_interval,
        checkpoint_dir=cfg.training.checkpoint_dir,
        exp_name=cfg.exp_name,
        project_name=cfg.project_name,
        wandb_enabled=cfg.training.wandb_enabled,
        log_sanity_check_images=cfg.training.get('log_sanity_check_images', False),
        resume=cfg.training.resume,
        resume_checkpoint=cfg.training.resume_checkpoint,
        reset_step=cfg.training.get('reset_step', False),
        optimizer_type=cfg.training.optimizer_type,
        adam_beta1=cfg.training.adam_beta1,
        adam_beta2=cfg.training.adam_beta2,
        adam_eps=cfg.training.adam_eps,
        lr_schedule=cfg.training.lr_schedule,
        min_lr=cfg.training.min_lr,
        device=device,
        num_workers=cfg.training.num_workers,
        gradient_accumulation_steps=cfg.training.get('gradient_accumulation_steps', 1),
        use_compile=cfg.training.get('use_compile', True),
    )

    # DataLoader configuration
    loader_config = DataLoaderConfig(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=cfg.training.shuffle,
        pin_memory=cfg.training.pin_memory,
        drop_last=cfg.training.drop_last,
    )

    # Create data loader (supports multiple datasets via ConcatDataset)
    train_loader = create_data_loader(data_configs, loader_config, horizon, horizon_skip)
    logging.info(f"Created data loader with {len(train_loader.dataset)} samples from {len(data_configs)} dataset(s)")

    # Create trainer
    trainer = Trainer(config)

    # Resume if needed
    if config.resume and config.resume_checkpoint:
        trainer.load_checkpoint(config.resume_checkpoint, reset_step=config.reset_step)

    # Start training
    trainer.train(train_loader)


if __name__ == "__main__":
    main()
