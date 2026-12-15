import io
import json
import logging
import os
import random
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
from accelerate import Accelerator, DistributedDataParallelKwargs
import wandb
from tqdm import tqdm

from models.predictor import Predictor
from models import PredictorConfig
from data import create_data_loader, DataLoaderConfig, LeRobotDataConfig
from data.loader import split_episodes
from data.utils import norm_stat_to_dict

# Enable cuDNN benchmark for faster training with consistent input sizes
torch.backends.cudnn.benchmark = True


def _job_memory_gb() -> float:
    """Current memory usage in GiB for OOM monitoring (job 29606630).

    Prefers the cgroup usage, which covers the whole SLURM step (all ranks +
    dataloader workers) and is the number that hit the --mem cap. Falls back to
    this process's RSS. Returns 0.0 if nothing is readable so it never crashes
    training.
    """
    for path in ("/sys/fs/cgroup/memory.current",  # cgroup v2
                 "/sys/fs/cgroup/memory/memory.usage_in_bytes"):  # cgroup v1
        try:
            with open(path) as f:
                return int(f.read()) / (1024 ** 3)
        except (OSError, ValueError):
            continue
    try:
        with open(f"/proc/{os.getpid()}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / (1024 ** 2)  # kB -> GiB
    except OSError:
        pass
    return 0.0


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
    checkpoint_dir: str = "/scratch/checkpoints/s5649552/HALlucinator"
    exp_name: str = "predictor"
    project_name: str = "predictor"

    # WandB
    wandb_enabled: bool = True
    # TensorBoard: the same scalars and images, in <checkpoint_dir>/tensorboard
    tensorboard_enabled: bool = False
    log_sanity_check_images: bool = False

    # Maximum number of checkpoints to keep (0 = keep all)
    max_checkpoints: int = 0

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

    # Workers
    num_workers: int = 4

    # Added after the review (review/REPO_REVIEW.md 1.10, 1.12, 2.8, 4).
    # Defaults keep the legacy training loop unless stated otherwise.
    seed: int | None = 0  # seeds torch, numpy, random and the dataloader (None = unseeded)
    val_fraction: float = 0.0  # held-out episode fraction per dataset (0 = legacy, no split)
    split_seed: int = 0
    val_batches: int = 20  # fixed validation batches evaluated every save_interval
    keep_best_only: bool = False  # True: delete the previous best checkpoint (legacy behaviour)
    augment: bool = True  # random image augmentation for training batches
    mask_padded_future: bool = False  # mask the flow loss on padded (out-of-episode) future frames
    # DDP find_unused_parameters. Kept True: besides secondary views, the
    # _null_action/_null_state parameters are unused in every step of a dataset
    # that always has actions and state, which DDP rejects when this is False.
    find_unused_parameters: bool = True
    grad_checkpointing: bool = True  # DiT activation checkpointing (disable for small models)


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
    def __init__(
        self,
        config: TrainingConfig,
        train_loader: DataLoader,
        val_loader: DataLoader | None = None,
        norm_stats: dict | None = None,
        data_split: dict | None = None,
    ):
        self.config = config
        self.val_loader = val_loader
        # Normalization stats and episode split used for this run, stored in
        # every checkpoint so evaluation reads them from there (review 1.7, 2.8)
        self.norm_stats = norm_stats
        self.data_split = data_split

        # Determine Accelerate mixed_precision setting
        if config.use_amp:
            mixed_precision = config.amp_dtype
            if mixed_precision == "bfloat16":
                mixed_precision = "bf16"
            elif mixed_precision == "float16":
                mixed_precision = "fp16"
        else:
            mixed_precision = "no"

        # Create Accelerator
        # Use find_unused_parameters=True because the model has data-dependent branches
        # (secondary-view conditioning may be present for some batches and absent for
        # others, and the null action/state tokens are unused whenever both are given)
        ddp_kwargs = DistributedDataParallelKwargs(find_unused_parameters=config.find_unused_parameters)
        self.accelerator = Accelerator(
            mixed_precision=mixed_precision,
            gradient_accumulation_steps=config.gradient_accumulation_steps,
            kwargs_handlers=[ddp_kwargs],
        )

        self.device = self.accelerator.device
        self.is_main = self.accelerator.is_main_process
        self._tb = None  # TensorBoard SummaryWriter, opened in train()

        # Initialize model on CPU (Accelerate handles device placement)
        model = Predictor(config.model_config)
        model._diffusion_transformer.grad_checkpointing = config.grad_checkpointing

        # Initialize optimizer
        trainable_params = model.get_trainable_parameters()
        if config.optimizer_type == "adamw":
            optimizer = optim.AdamW(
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
            scheduler = optim.lr_scheduler.CosineAnnealingLR(
                optimizer,
                T_max=config.num_train_steps - config.warmup_steps,
                eta_min=config.min_lr,
            )
        else:
            scheduler = None

        # Prepare with Accelerate (handles DDP wrapping, device placement, distributed sampler)
        # NOTE: Do NOT pass scheduler to accelerator.prepare() — Accelerate's
        # AcceleratedScheduler auto-steps on optimizer.step(), which conflicts with
        # our manual warmup + scheduler.step() logic and breaks state restoration on resume.
        self.model, self.optimizer, self.train_loader = \
            self.accelerator.prepare(model, optimizer, train_loader)
        self.scheduler = scheduler

        # Re-apply channels_last to VAE conv weights for performance (VAE mode only)
        unwrapped = self.accelerator.unwrap_model(self.model)
        if config.model_config.encoder_type == "vae":
            unwrapped._image_encoder.vae = unwrapped._image_encoder.vae.to(
                memory_format=torch.channels_last
            )

        # Initialize EMA on the unwrapped model (before compile, so parameter names are clean)
        self.ema = EMA(unwrapped, decay=config.ema_decay) if config.ema_decay else None

        # Compile model for faster training (PyTorch 2.0+) — must be after prepare()
        if config.use_compile and torch.cuda.is_available():
            if self.is_main:
                logging.info("Compiling model with torch.compile()...")
            self.model = torch.compile(self.model, mode="default")

        # Training state
        self.step = 0
        self.epoch = 0
        self.best_loss = float('inf')
        self.best_step = None
        self._losses_since_save: list[float] = []
        self._prev_cnn_stats = None

        # Setup checkpoint directory (only on main process)
        self.checkpoint_dir = Path(config.checkpoint_dir) / config.exp_name
        if self.is_main:
            self.checkpoint_dir.mkdir(parents=True, exist_ok=True)

    def save_checkpoint(self, step: int, loss: float = None):
        """Save training checkpoint (main process only)."""
        self.accelerator.wait_for_everyone()
        if not self.is_main:
            return

        unwrapped_model = self.accelerator.unwrap_model(self.model)

        # Only save trainable parameters (excludes frozen VAE & V-JEPA weights),
        # plus buffers of trainable submodules (e.g. CNN encoder latent stats)
        def _root_module(name: str) -> str:
            parts = name.removeprefix("_orig_mod.").split('.')
            return parts[0]

        trainable_names = {name for name, p in unwrapped_model.named_parameters() if p.requires_grad}
        trainable_roots = {_root_module(name) for name in trainable_names}
        buffer_names = {
            name for name, _ in unwrapped_model.named_buffers()
            if _root_module(name) in trainable_roots
        }
        trainable_state_dict = {
            name: param for name, param in unwrapped_model.state_dict().items()
            if name in trainable_names or name in buffer_names
        }

        checkpoint = {
            'step': step,
            'epoch': self.epoch,
            'model_state_dict': trainable_state_dict,
            'optimizer_state_dict': self.optimizer.state_dict(),
            'config': dataclasses.asdict(self.config),
            'best_loss': self.best_loss,
            'best_step': self.best_step,
            'norm_stats': self.norm_stats,
            'data_split': self.data_split,
            'selection_metric': 'val_loss' if self.val_loader is not None else 'train_loss',
        }

        if self.scheduler is not None:
            checkpoint['scheduler_state_dict'] = self.scheduler.state_dict()

        # Save GradScaler state for fp16 AMP (not needed for bf16 but harmless)
        if hasattr(self.accelerator, 'scaler') and self.accelerator.scaler is not None:
            checkpoint['scaler_state_dict'] = self.accelerator.scaler.state_dict()

        if self.ema is not None:
            checkpoint['ema_shadow'] = self.ema.shadow

        # Check if this is the best checkpoint
        is_best = loss is not None and loss < self.best_loss
        if is_best:
            # Delete the previous best only when asked to (keep_best_only); it may
            # be referenced by an experiment
            if self.best_step is not None and self.config.keep_best_only:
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

        # Use buffer to avoid direct file handle issues
        buffer = io.BytesIO()
        torch.save(checkpoint, buffer)
        buffer.seek(0)

        with open(checkpoint_path, 'wb') as f:
            f.write(buffer.getvalue())

        logging.info(f"Saved checkpoint to {checkpoint_path}" + (f" (new best: {loss:.4f})" if is_best else ""))

        # Create latest checkpoint as symlink
        latest_path = self.checkpoint_dir / "checkpoint_latest.pt"
        if latest_path.exists() or latest_path.is_symlink():
            latest_path.unlink()
        latest_path.symlink_to(checkpoint_path.name)

        # best.json names the checkpoint selected on the validation loss, so
        # downstream jobs can find it without loading a checkpoint
        if is_best:
            best_json = self.checkpoint_dir / "best.json"
            tmp = best_json.with_suffix(".json.tmp")
            tmp.write_text(json.dumps({"step": step, "val_loss": float(loss),
                                       "checkpoint": checkpoint_path.name}, indent=2))
            os.replace(tmp, best_json)

        # Prune old checkpoints if max_checkpoints is set
        if self.config.max_checkpoints > 0:
            ckpts = sorted(
                self.checkpoint_dir.glob("checkpoint_[0-9]*.pt"),
                key=lambda p: p.stat().st_mtime,
            )
            # Never delete the best checkpoint
            best_path = self.checkpoint_dir / f"checkpoint_{self.best_step}.pt" if self.best_step else None
            while len(ckpts) > self.config.max_checkpoints:
                oldest = ckpts.pop(0)
                if best_path and oldest.resolve() == best_path.resolve():
                    continue
                oldest.unlink()
                logging.info(f"Pruned old checkpoint: {oldest}")

    def load_checkpoint(self, checkpoint_path: str, reset_step: bool = False):
        """Load training checkpoint.

        Args:
            checkpoint_path: Path to checkpoint file.
            reset_step: If True, reset step/epoch counters and optimizer/scheduler state
                       (useful for fine-tuning on a different dataset).
        """
        checkpoint = torch.load(checkpoint_path, map_location=self.device, weights_only=False)

        # The post-review flags change what the network computes without
        # changing its state-dict keys; refuse to silently flip them on resume
        saved_mc = (checkpoint.get('config') or {}).get('model_config') or {}
        cur_mc = dataclasses.asdict(self.config.model_config)
        legacy_defaults = dataclasses.asdict(PredictorConfig())
        for key in ('dim_aware_tokens', 'causal_action_conditioning', 'history_offsets',
                    'future_offsets', 'action_offsets'):
            saved = saved_mc.get(key, legacy_defaults[key])
            if saved != cur_mc[key] and not reset_step:
                raise RuntimeError(
                    f"Resuming {checkpoint_path} with {key}={cur_mc[key]!r}, but it was trained "
                    f"with {key}={saved!r}. Override the config to match, or start a new run."
                )

        # Clean state dict keys (handle torch.compile _orig_mod. prefix for backward compat)
        state_dict = checkpoint['model_state_dict']
        cleaned = {}
        for k, v in state_dict.items():
            if k.startswith("_orig_mod."):
                cleaned[k[len("_orig_mod."):]] = v
            else:
                cleaned[k] = v

        unwrapped_model = self.accelerator.unwrap_model(self.model)
        # If model was torch.compiled, unwrap the OptimizedModule to get the original
        target = unwrapped_model._orig_mod if hasattr(unwrapped_model, "_orig_mod") else unwrapped_model
        # Semi-strict loading: allow missing keys (frozen encoder weights are
        # re-initialized from pretrained sources), but reject unexpected keys.
        missing, unexpected = target.load_state_dict(cleaned, strict=False)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in checkpoint: {unexpected}")
        if self.is_main and missing:
            logging.info(f"Keys not in checkpoint (using pretrained init): {len(missing)} keys")

        if reset_step:
            # For fine-tuning: only load model weights, reset everything else
            self.step = 0
            self.epoch = 0
            if self.is_main:
                logging.info(f"Loaded model weights from {checkpoint_path} (reset step to 0 for fine-tuning)")
        else:
            # Normal resume: restore full training state
            self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
            self.step = checkpoint['step']
            self.epoch = checkpoint['epoch']

            # Restore best checkpoint tracking (Issue #3)
            if 'best_loss' in checkpoint:
                self.best_loss = checkpoint['best_loss']
            if 'best_step' in checkpoint:
                self.best_step = checkpoint['best_step']

            if self.scheduler is not None and 'scheduler_state_dict' in checkpoint:
                self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])

            # Restore GradScaler state for fp16 AMP
            if (hasattr(self.accelerator, 'scaler') and self.accelerator.scaler is not None
                    and 'scaler_state_dict' in checkpoint):
                self.accelerator.scaler.load_state_dict(checkpoint['scaler_state_dict'])

            if self.is_main:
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
            secondary_images: Dict[str, torch.Tensor] | None = None,
            future_is_pad: torch.Tensor | None = None,
    ) -> Dict[str, float]:
        """Single training step. Accelerate handles AMP and gradient sync."""
        self.model.train()

        # Apply warmup
        if self.step < self.config.warmup_steps:
            lr = self.get_lr()
            for param_group in self.optimizer.param_groups:
                param_group['lr'] = lr

        # Forward pass (Accelerate handles autocast)
        # Call via __call__ / forward() so DDP can intercept for gradient sync
        extra = {}
        if self.config.mask_padded_future and future_is_pad is not None:
            extra["future_is_pad"] = future_is_pad
        loss_dict = self.model(
            observation, actions, state=state,
            action_mask=action_mask, state_mask=state_mask,
            secondary_images=secondary_images, **extra,
        )

        loss = loss_dict["loss"]

        # Backward pass (Accelerate handles scaling and gradient sync)
        self.accelerator.backward(loss)

        # Initialize norms (will be computed only on sync_gradients)
        grad_norm = 0.0
        param_norm = 0.0

        # Only perform optimizer operations on actual gradient sync (real optimizer steps)
        if self.accelerator.sync_gradients:
            # Gradient clipping
            if self.config.gradient_clip > 0:
                self.accelerator.clip_grad_norm_(
                    self.accelerator.unwrap_model(self.model).get_trainable_parameters(),
                    self.config.gradient_clip,
                )

            # Compute gradient and parameter norms BEFORE zero_grad
            for p in self.accelerator.unwrap_model(self.model).get_trainable_parameters():
                param_norm += p.data.norm(2).item() ** 2
                if p.grad is not None:
                    grad_norm += p.grad.data.norm(2).item() ** 2

            # Optimizer step
            self.optimizer.step()
            self.optimizer.zero_grad()

            # Update EMA only on optimizer steps
            if self.ema is not None:
                self.ema.update()

            # Update scheduler only on optimizer steps
            if self.scheduler is not None and self.step >= self.config.warmup_steps:
                self.scheduler.step()

            # Increment step on actual optimizer steps
            self.step += 1

        metrics = {
            'loss': loss.detach().item(),
            'lr': self.get_lr(),
            'grad_norm': grad_norm ** 0.5 if self.accelerator.sync_gradients else 0.0,
            'param_norm': param_norm ** 0.5 if self.accelerator.sync_gradients else 0.0,
        }
        # Extra loss components (e.g. flow_loss/recon_loss in CNN encoder mode)
        metrics.update({
            k: v.detach().item() for k, v in loss_dict.items() if k != 'loss'
        })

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
            secondary_images: Dict[str, torch.Tensor] | None = None,
    ) -> None:
        """Log predicted future images to wandb and/or TensorBoard (main process only)."""
        if not self.is_main:
            return

        unwrapped = self.accelerator.unwrap_model(self.model)
        unwrapped.eval()

        # Predict future frames
        predicted_images = unwrapped.predict_future(
            observation,
            actions,
            state=state,
            action_mask=action_mask,
            state_mask=state_mask,
            decode_to_images=True,
            secondary_images=secondary_images,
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
        images_to_log.append(("predicted", concat_frames, f"Step {step}: Predicted future frames"))

        # Log input camera views from first example
        input_views = []
        for view_name, view_tensor in observation.items():
            for view in view_tensor[0][len(horizon_frames):]:
                view_img = view.cpu().numpy()
                # Convert from [-1, 1] to [0, 255] uint8
                view_img = ((view_img + 1) * 127.5).clip(0, 255).astype(np.uint8)
                input_views.append(view_img)
        concat_input = np.concatenate(input_views, axis=1)
        images_to_log.append(("ground_truth", concat_input, f"Step {step}: Ground Truth"))

        if self.config.wandb_enabled:
            wandb.log({"predicted_future_images": [wandb.Image(img, caption=cap)
                                                   for _, img, cap in images_to_log]}, step=step)
        if self._tb is not None:
            for tag, img, _ in images_to_log:
                self._tb.add_image(f"predicted_future_images/{tag}", img, step, dataformats="HWC")

        unwrapped.train()

    @torch.no_grad()
    def validate(self) -> float | None:
        """Validation flow loss on the first `val_batches` held-out batches with
        fixed noise and fixed flow-matching timesteps, so the number is
        comparable across checkpoints (review 1.10)."""
        if self.val_loader is None:
            return None
        unwrapped = self.accelerator.unwrap_model(self.model)
        was_training = unwrapped.training
        unwrapped.eval()
        t_min, t_max = Predictor._TIMESTEP_MIN, Predictor._TIMESTEP_MAX
        total, count = 0.0, 0
        for i, batch in enumerate(self.val_loader):
            if i >= self.config.val_batches:
                break
            observation = {k: v.to(self.device) for k, v in batch["observation"].items()}
            b = next(iter(observation.values())).shape[0]

            def _dev(key, batch=batch):
                return batch[key].to(self.device) if batch.get(key) is not None else None

            gen = torch.Generator(device=self.device)
            gen.manual_seed(10_000 + i)
            timestep = torch.linspace(t_min, t_max, b, device=self.device)
            with self.accelerator.autocast():
                out = unwrapped(
                    observation, _dev("actions"), state=_dev("state"),
                    action_mask=_dev("action_mask"), state_mask=_dev("state_mask"),
                    secondary_images=None if batch.get("secondary_images") is None else {
                        k: v.to(self.device) for k, v in batch["secondary_images"].items()},
                    future_is_pad=_dev("future_is_pad") if self.config.mask_padded_future else None,
                    noise_generator=gen, timestep=timestep,
                )
            total += out.get("flow_loss", out["loss"]).float().item()
            count += 1
        unwrapped.train(was_training)
        val = total / max(count, 1)
        val = self.accelerator.reduce(torch.tensor(val, device=self.device), reduction="mean").item()
        return val

    def _cnn_stats_metrics(self) -> dict[str, float]:
        """Norms of the CNN latent stats and their drift since the last log (review 1.13)."""
        enc = self.accelerator.unwrap_model(self.model)._image_encoder
        if not hasattr(enc, "latent_mean"):
            return {}
        mean, std = enc.latent_mean.detach().float(), enc.latent_std.detach().float()
        out = {"cnn_latent_mean_norm": mean.norm().item(), "cnn_latent_std_mean": std.mean().item()}
        if self._prev_cnn_stats is not None:
            pm, ps = self._prev_cnn_stats
            out["cnn_latent_mean_drift"] = (mean - pm).norm().item()
            out["cnn_latent_std_drift"] = (std - ps).norm().item()
        self._prev_cnn_stats = (mean.clone(), std.clone())
        return out

    def train(self):
        """Main training loop."""
        if self.is_main:
            logging.info(f"Starting training from step {self.step}")

        self._tb = None
        if self.config.tensorboard_enabled and self.is_main:
            from torch.utils.tensorboard import SummaryWriter

            tb_dir = self.checkpoint_dir / "tensorboard"
            # On resume, drop the events logged after the checkpoint (steps above
            # self.step), so a restarted run does not draw two overlapping curves.
            # Events at self.step itself were logged before that checkpoint was saved.
            self._tb = SummaryWriter(log_dir=str(tb_dir), purge_step=self.step + 1 if self.step else None)
            logging.info(f"TensorBoard logs: {tb_dir}")

        # Initialize WandB (main process only)
        if self.config.wandb_enabled and self.is_main:
            wandb_id_file = self.checkpoint_dir / "wandb_id.txt"
            if self.step == 0:
                # New run
                wandb.init(
                    project=self.config.project_name,
                    name=self.config.exp_name,
                    config=dataclasses.asdict(self.config),
                )
                wandb_id_file.write_text(wandb.run.id)

                # Sanity check: log all timestep images from first sample
                if self.config.log_sanity_check_images:
                    loader_it = iter(self.train_loader)
                    # Advance until we find a batch whose first sample shows real temporal
                    # variation (robot may not move for many frames at episode start).
                    first_batch = None
                    for _ in range(50):
                        candidate = next(loader_it)
                        frames = candidate['observation']['image'][0]  # [T, H, W, C]
                        if frames.std() > 1e-2:
                            first_batch = candidate
                            break
                    if first_batch is None:
                        first_batch = candidate  # use last candidate if none passed threshold
                        logging.warning("Sanity check: no batch with temporal variation found in 50 attempts")
                    obs = first_batch['observation']
                    # Concatenate all T frames from sample 0 horizontally (same as eval ground truth logging)
                    input_views = []
                    for view_tensor in obs.values():
                        for frame in view_tensor[0]:  # iterate over T frames [H, W, C]
                            frame_img = frame.detach().cpu().numpy()
                            frame_img = ((frame_img + 1) * 127.5).clip(0, 255).astype(np.uint8)
                            input_views.append(frame_img)
                    concat_input = np.concatenate(input_views, axis=1)
                    wandb.log({"sanity_check_frames": [wandb.Image(concat_input, caption="Sanity check: input frames")]}, step=0)
                    logging.info(f"Logged sanity check frames to wandb")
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
            disable=not self.is_main,
        )

        accumulated_metrics = {}

        # Zero gradients at start
        self.optimizer.zero_grad()

        while self.step < self.config.num_train_steps:
            for batch in self.train_loader:
                # Move batch to device
                observation = {k: v.to(self.device, non_blocking=True) for k, v in batch["observation"].items()}
                actions = batch["actions"].to(self.device, non_blocking=True) if batch["actions"] is not None else None
                state = batch["state"].to(self.device, non_blocking=True) if batch["state"] is not None else None
                action_mask = batch["action_mask"].to(self.device, non_blocking=True) if batch.get("action_mask") is not None else None
                state_mask = batch["state_mask"].to(self.device, non_blocking=True) if batch.get("state_mask") is not None else None
                secondary_images = None
                if batch.get("secondary_images") is not None:
                    secondary_images = {k: v.to(self.device, non_blocking=True) for k, v in batch["secondary_images"].items()}
                future_is_pad = batch["future_is_pad"].to(self.device, non_blocking=True) if batch.get("future_is_pad") is not None else None

                # Accelerate accumulation context handles grad sync and loss scaling
                with self.accelerator.accumulate(self.model):
                    metrics = self.train_step(
                        observation, actions=actions, state=state,
                        action_mask=action_mask, state_mask=state_mask,
                        secondary_images=secondary_images,
                        future_is_pad=future_is_pad,
                    )
                self._losses_since_save.append(metrics['loss'])

                # Accumulate metrics
                for k, v in metrics.items():
                    if k not in accumulated_metrics:
                        accumulated_metrics[k] = []
                    accumulated_metrics[k].append(v)

                # Only perform step-based operations on actual optimizer steps
                if self.accelerator.sync_gradients:
                    # Logging (main process only)
                    if self.is_main and self.step % self.config.log_interval == 0 and self.step > 0:
                        avg_metrics = {
                            k: sum(v) / len(v) for k, v in accumulated_metrics.items()
                        }
                        log_str = ", ".join(f"{k}={v:.4f}" for k, v in avg_metrics.items())
                        mem_gb = _job_memory_gb()
                        pbar.write(f"Step {self.step}: {log_str}, mem={mem_gb:.1f}GB")
                        cnn_stats = self._cnn_stats_metrics()

                        self._log_scalars({**avg_metrics, **cnn_stats, "mem_gb": mem_gb}, self.step)

                        accumulated_metrics = {}

                    # Checkpointing
                    if self.step % self.config.save_interval == 0 and self.step > 0:
                        # Selection metric: fixed-noise validation loss when a
                        # held-out split exists; otherwise the mean training loss
                        # since the previous save (the legacy code used the last
                        # mini-batch only, review 1.10)
                        val_loss = self.validate()
                        if val_loss is not None:
                            sel_loss = val_loss
                            if self.is_main:
                                pbar.write(f"Step {self.step}: val_loss={val_loss:.4f}")
                                self._log_scalars({"val_loss": val_loss}, self.step)
                        else:
                            sel_loss = sum(self._losses_since_save) / max(len(self._losses_since_save), 1)
                        self._losses_since_save = []
                        self.save_checkpoint(self.step, loss=sel_loss)

                    # Log predicted future images (main process only, decodable encoders only)
                    if (
                        self.is_main
                        and (self.config.wandb_enabled or self._tb is not None)
                        and self.config.model_config.encoder_type in ("vae", "cnn")
                        and self.step % self.config.eval_interval == 0
                        and self.step > 0
                    ):
                        self._log_predictions(observation, actions, state, self.step,
                                              action_mask=action_mask, state_mask=state_mask,
                                              secondary_images=secondary_images)

                    # Update progress bar
                    if self.is_main:
                        pbar.update(1)

                if self.step >= self.config.num_train_steps:
                    break

            self.epoch += 1

        # Final checkpoint
        self.save_checkpoint(self.step, loss=self.best_loss)
        if self.is_main:
            logging.info("Training completed!")
        if self._tb is not None:
            self._tb.close()
        pbar.close()

    def _log_scalars(self, metrics: dict[str, float], step: int) -> None:
        """Scalars to wandb and/or TensorBoard (main process only)."""
        if self.config.wandb_enabled:
            wandb.log(metrics, step=step)
        if self._tb is not None:
            for k, v in metrics.items():
                self._tb.add_scalar(k, float(v), step)


@hydra.main(version_base=None, config_path="../configs", config_name="config")
def main(cfg: DictConfig) -> None:
    """Main entry point."""
    init_logging()

    # Log the config
    logging.info(f"Configuration:\n{OmegaConf.to_yaml(cfg)}")

    horizon = cfg.horizon
    horizon_skip = cfg.horizon_skip

    seed = cfg.training.get('seed', 0)
    if seed is not None:
        from accelerate.utils import set_seed

        random.seed(seed)
        np.random.seed(seed)
        torch.manual_seed(seed)
        set_seed(seed)

    # Frame/action offsets (None = legacy layout derived from horizon/horizon_skip)
    def _offs(key):
        v = cfg.get(key, None)
        return list(v) if v is not None else None

    offsets = {
        "history": _offs("history_offsets"),
        "future": _offs("future_offsets"),
        "action": _offs("action_offsets"),
    }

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
            secondary_image_keys=list(ds_cfg.get('secondary_image_keys', [])),
            streaming=ds_cfg.get('streaming', False),
        )
        data_configs.append(data_config)
        logging.info(f"Added dataset: {ds_cfg.repo_id}")

    # Apply global override before collecting secondary keys
    if cfg.get('disable_secondary_images', False):
        for dc in data_configs:
            dc.secondary_image_keys = []

    # Collect unique secondary image keys across all datasets
    all_secondary_keys = []
    for dc in data_configs:
        for sk in dc.secondary_image_keys:
            if sk not in all_secondary_keys:
                all_secondary_keys.append(sk)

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
        max_action_dim=cfg.model.get("max_action_dim", 32),
        max_state_dim=cfg.model.get("max_state_dim", 32),
        secondary_image_keys=all_secondary_keys,
        encoder_type=cfg.model.get("encoder_type", "vae"),
        cnn_base_channels=cfg.model.get("cnn_base_channels", 32),
        recon_loss_weight=cfg.model.get("recon_loss_weight", 1.0),
        vlm_model_name=cfg.model.get("vlm_model_name", "HuggingFaceTB/SmolVLM2-500M-Video-Instruct"),
        xvla_model_name=cfg.model.get("xvla_model_name", "lerobot/xvla-libero"),
        video_encoder_type=cfg.model.get("video_encoder_type", "vjepa2"),
        dino_repo=cfg.model.get("dino_repo", "facebook/dinov3-vits16-pretrain-lvd1689m"),
        use_video_conditioning=cfg.model.get("use_video_conditioning", True),
        dim_aware_tokens=cfg.model.get("dim_aware_tokens", False),
        causal_action_conditioning=cfg.model.get("causal_action_conditioning", False),
        history_offsets=offsets["history"],
        future_offsets=offsets["future"],
        action_offsets=offsets["action"],
        cnn_stats_mode=cfg.model.get("cnn_stats_mode", "freeze"),
    )

    # Create training config from hydra config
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
        tensorboard_enabled=cfg.training.get('tensorboard_enabled', False),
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
        num_workers=cfg.training.num_workers,
        gradient_accumulation_steps=cfg.training.get('gradient_accumulation_steps', 1),
        use_compile=cfg.training.get('use_compile', True),
        max_checkpoints=cfg.training.get('max_checkpoints', 3),
        seed=seed,
        val_fraction=cfg.training.get('val_fraction', 0.0),
        split_seed=cfg.training.get('split_seed', 0),
        val_batches=cfg.training.get('val_batches', 20),
        keep_best_only=cfg.training.get('keep_best_only', False),
        augment=cfg.training.get('augment', True),
        mask_padded_future=cfg.training.get('mask_padded_future', False),
        find_unused_parameters=cfg.training.get('find_unused_parameters', True),
        grad_checkpointing=cfg.training.get('grad_checkpointing', True),
    )

    # DataLoader configuration
    loader_config = DataLoaderConfig(
        batch_size=config.batch_size,
        num_workers=config.num_workers,
        shuffle=cfg.training.shuffle,
        pin_memory=cfg.training.pin_memory,
        drop_last=cfg.training.drop_last,
        persistent_workers=cfg.training.get('persistent_workers', True),
        prefetch_factor=cfg.training.get('prefetch_factor', 4),
    )

    # Normalization overrides (review 1.7): a global `norm_override` applies to
    # every dataset; a per-dataset `norm_override` wins
    global_override = cfg.get('norm_override', None)
    norm_overrides = {}
    for ds_cfg in cfg.datasets:
        ov = ds_cfg.get('norm_override', None) or global_override
        if ov is not None:
            norm_overrides[ds_cfg.repo_id] = OmegaConf.to_container(ov, resolve=True)

    # Episode-level train/val split (review 2.8)
    data_split = None
    train_episodes = None
    if config.val_fraction > 0:
        from lerobot.datasets.lerobot_dataset import LeRobotDatasetMetadata

        data_split, train_episodes = {}, {}
        for dc in data_configs:
            total = LeRobotDatasetMetadata(dc.repo_id).total_episodes
            train_eps, val_eps = split_episodes(total, config.val_fraction, config.split_seed)
            data_split[dc.repo_id] = {"train": train_eps, "val": val_eps,
                                      "val_fraction": config.val_fraction, "seed": config.split_seed}
            train_episodes[dc.repo_id] = train_eps
            logging.info(f"{dc.repo_id}: {len(train_eps)} train / {len(val_eps)} val episodes")

    # Create data loader (supports multiple datasets via ConcatDataset)
    train_loader = create_data_loader(
        data_configs, loader_config, horizon, horizon_skip,
        offsets=offsets, augment=config.augment, episodes=train_episodes,
        norm_overrides=norm_overrides, seed=seed,
    )
    logging.info(f"Created streaming data loader from {len(data_configs)} dataset(s)")

    val_loader = None
    if data_split is not None:
        val_loader_config = dataclasses.replace(loader_config, shuffle=False, drop_last=False,
                                                persistent_workers=False)
        val_loader = create_data_loader(
            data_configs, val_loader_config, horizon, horizon_skip,
            offsets=offsets, augment=False,
            episodes={k: v["val"] for k, v in data_split.items()},
            norm_overrides=norm_overrides, seed=seed,
        )

    # Normalization stats actually used, per dataset (stored in checkpoints)
    per_dataset = {}
    for dc, ds in zip(data_configs, train_loader.dataset.datasets, strict=True):
        ns = ds.norm_stats
        per_dataset[dc.repo_id] = {
            "action": norm_stat_to_dict(ns.actions) if ns else None,
            "state": norm_stat_to_dict(ns.state) if ns else None,
            "override": norm_overrides.get(dc.repo_id),
        }
    first = next(iter(per_dataset.values()))
    shared = all(v["action"] == first["action"] and v["state"] == first["state"]
                 for v in per_dataset.values())
    norm_stats = {
        "per_dataset": per_dataset,
        # Top-level stats only when every dataset maps actions/state identically
        "action": first["action"] if shared else None,
        "state": first["state"] if shared else None,
    }
    if not shared:
        logging.warning("Datasets use different action/state normalization; set norm_override "
                        "to share one (review 1.7)")

    # Create trainer (Accelerate is initialized inside)
    trainer = Trainer(config, train_loader, val_loader=val_loader,
                      norm_stats=norm_stats, data_split=data_split)

    effective_batch_size = config.batch_size * config.gradient_accumulation_steps * trainer.accelerator.num_processes
    logging.info(f"Effective batch size: {effective_batch_size} "
                 f"(batch_size={config.batch_size} × accum={config.gradient_accumulation_steps} × gpus={trainer.accelerator.num_processes})")

    # Resume if needed
    if config.resume and config.resume_checkpoint:
        trainer.load_checkpoint(config.resume_checkpoint, reset_step=config.reset_step)

    # Start training
    trainer.train()


if __name__ == "__main__":
    main()
