import os
import random
import argparse
from datetime import datetime

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from tqdm import tqdm
import wandb

from lerobot.common.datasets.lerobot_dataset import LeRobotDataset
from lerobot.common.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from models.ac_predictor import vit_ac_predictor


def encode_dataset(dataset, policy, device, batch_size=32):
    """Encode a dataset using the policy's vision model"""
    dataloader = DataLoader(dataset, batch_size=batch_size)
    for batch in dataloader:
        observation = {
            "observation.state": batch["observation.state"].to(device),
            "observation.image": batch["observation.images.up"].to(device),
            "action": batch["action"].to(device),
            "task": batch["task"],
        }
        images, _ = policy.prepare_images(observation)
        encoded = policy.model.vlm_with_expert.get_vlm_model().vision_model(
            pixel_values=images[0].to(dtype=policy.model.vlm_with_expert.get_vlm_model().vision_model.dtype),
        ).last_hidden_state
        yield encoded, observation["action"], observation["observation.state"]


def save_checkpoint(model, optimizer, epoch, loss, path):
    """Save model checkpoint"""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss,
    }
    torch.save(checkpoint, path)


def load_checkpoint(model, optimizer, path):
    """Load model checkpoint"""
    checkpoint = torch.load(path)
    model.load_state_dict(checkpoint['model_state_dict'])
    optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
    return checkpoint['epoch'], checkpoint['loss']


def train(args):
    """Train the latent predictor model"""
    # Initialize wandb for experiment tracking
    if args.use_wandb:
        wandb.init(
            project=args.wandb_project,
            name=args.wandb_run_name or f"predictor_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            config=vars(args),
            tags=args.wandb_tags
        )

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load dataset first to get action dimension
    dataset = LeRobotDataset(args.dataset_path)
    action_dim = dataset.features['action']['shape'][0]
    print(f"Using action dimension: {action_dim} from dataset")

    # Load policy model
    policy = SmolVLAPolicy.from_pretrained(args.policy_model).to(device)
    policy.eval()  # Set to eval mode since we're not training it

    # Initialize predictor model
    predictor = vit_ac_predictor(
        img_size=(args.img_height, args.img_width),
        depth=args.predictor_depth,
        action_embed_dim=action_dim,
        predictor_embed_dim=args.embed_dim,
        patch_size=args.patch_size,
        num_frames=args.num_frames
    ).to(device)

    if args.use_wandb:
        wandb.watch(predictor, log="all", log_freq=args.wandb_log_freq)

    # Setup optimizer and scheduler
    optimizer = optim.Adam(predictor.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay)
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Setup loss function
    criterion = nn.L1Loss()

    # Split into episodes for episodic training
    episodes = [LeRobotDataset(args.dataset_path, episodes=[i]) for i in range(dataset.num_episodes)]

    # Create validation set (20% of episodes)
    val_split = int(len(episodes) * 0.8)
    train_episodes = episodes[:val_split]
    val_episodes = episodes[val_split:]

    print(f"Training on {len(train_episodes)} episodes, validating on {len(val_episodes)} episodes")

    # Create output directory for checkpoints
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(args.output_dir, f"predictor_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Training loop
    best_val_loss = float('inf')
    start_epoch = 0

    # Load checkpoint if specified
    if args.checkpoint and os.path.exists(args.checkpoint):
        start_epoch, _ = load_checkpoint(predictor, optimizer, args.checkpoint)
        print(f"Loaded checkpoint from {args.checkpoint}, starting from epoch {start_epoch + 1}")

    for epoch in range(start_epoch, args.epochs):
        predictor.train()
        epoch_loss = 0.0
        random.shuffle(train_episodes)

        # Training phase
        with tqdm(total=len(train_episodes), desc=f"Epoch {epoch + 1}/{args.epochs}") as pbar:
            for episode_idx, episode in enumerate(train_episodes):
                episode_loss = 0.0
                last_pred = None

                for encoded, action, state in encode_dataset(episode, policy, device, batch_size=args.batch_size):
                    optimizer.zero_grad()

                    # Predict next latent representation
                    pred = predictor(encoded.float(), action.unsqueeze(1), state.unsqueeze(1))

                    # Handle sequential prediction if available
                    if last_pred is not None:
                        pred = torch.cat([last_pred.unsqueeze(0), pred], dim=0)
                        target_encoded = encoded
                    else:
                        # Skip first prediction as we don't have a previous frame
                        target_encoded = encoded[1:]

                    # Save last prediction for next iteration
                    last_pred = pred[-1].detach()

                    # Remove last prediction as we don't have a target for it
                    pred = pred[:-1]

                    # Compute loss
                    loss = criterion(pred, target_encoded)

                    # Backpropagation
                    loss.backward()

                    # Gradient clipping
                    if args.clip_grad > 0:
                        nn.utils.clip_grad_norm_(predictor.parameters(), args.clip_grad)

                    # Update weights
                    optimizer.step()

                    episode_loss += loss.item()

                    # Log batch metrics to wandb if enabled and according to frequency
                    if args.use_wandb and args.wandb_log_batch:
                        wandb.log({
                            "batch_loss": loss.item(),
                            "learning_rate": optimizer.param_groups[0]['lr'],
                        })

                if len(episode) > 0:
                    episode_loss /= len(episode)
                    epoch_loss += episode_loss

                pbar.update(1)
                pbar.set_postfix({"loss": f"{episode_loss:.4f}"})

        avg_epoch_loss = epoch_loss / len(train_episodes) if train_episodes else 0
        print(f"Epoch {epoch + 1} training loss: {avg_epoch_loss:.4f}")

        # Validation phase
        predictor.eval()
        val_loss = 0.0

        with torch.no_grad():
            for episode in val_episodes:
                episode_val_loss = 0.0
                last_pred = None

                for encoded, action, state in encode_dataset(episode, policy, device, batch_size=args.batch_size):
                    # Predict next latent representation
                    pred = predictor(encoded.float(), action.unsqueeze(1), state.unsqueeze(1))

                    if last_pred is not None:
                        pred = torch.cat([last_pred.unsqueeze(0), pred], dim=0)
                        target_encoded = encoded
                    else:
                        target_encoded = encoded[1:]

                    last_pred = pred[-1].detach()
                    pred = pred[:-1]

                    # Compute loss
                    loss = criterion(pred, target_encoded)
                    episode_val_loss += loss.item()

                if len(episode) > 0:
                    episode_val_loss /= len(episode)
                    val_loss += episode_val_loss

        avg_val_loss = val_loss / len(val_episodes) if val_episodes else 0
        print(f"Epoch {epoch + 1} validation loss: {avg_val_loss:.4f}")

        # Log epoch metrics to wandb if enabled
        if args.use_wandb:
            current_lr = optimizer.param_groups[0]['lr']
            wandb.log({
                "epoch": epoch + 1,
                "train_loss": avg_epoch_loss,
                "val_loss": avg_val_loss,
                "learning_rate": current_lr,
            })

        # Update learning rate based on validation loss
        scheduler.step(avg_val_loss)

        # Save checkpoint for each epoch
        checkpoint_path = os.path.join(output_dir, f"predictor_epoch_{epoch + 1}.pt")
        save_checkpoint(predictor, optimizer, epoch + 1, avg_epoch_loss, checkpoint_path)

        # Save best model
        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            best_model_path = os.path.join(output_dir, "predictor_best.pt")
            save_checkpoint(predictor, optimizer, epoch + 1, avg_val_loss, best_model_path)
            print(f"New best model saved with validation loss: {best_val_loss:.4f}")

            # Upload best model to wandb if enabled
            if args.use_wandb and args.wandb_save_model:
                wandb.save(best_model_path)

    print(f"Training complete. Best validation loss: {best_val_loss:.4f}")

    # Close wandb run if it was used
    if args.use_wandb:
        wandb.finish()

    return predictor


def parse_args():
    """Parse command line arguments"""
    parser = argparse.ArgumentParser(description="Train latent predictor model")

    # Dataset parameters
    parser.add_argument("--dataset_path", type=str, default="lerobot/svla_so101_pickplace",
                        help="Path to the dataset")

    # Model parameters
    parser.add_argument("--policy_model", type=str, default="lerobot/smolvla_base",
                        help="Name or path of the policy model")
    parser.add_argument("--img_height", type=int, default=512,
                        help="Image height for the predictor model")
    parser.add_argument("--img_width", type=int, default=512,
                        help="Image width for the predictor model")
    parser.add_argument("--predictor_depth", type=int, default=8,
                        help="Depth of the predictor model")
    parser.add_argument("--action_dim", type=int, default=6,
                        help="Dimension of action embeddings")
    parser.add_argument("--embed_dim", type=int, default=768,
                        help="Dimension of the predictor embeddings")
    parser.add_argument("--patch_size", type=int, default=16,
                        help="Patch size for vision model")
    parser.add_argument("--num_frames", type=int, default=64,
                        help="Number of frames to predict")

    # Training parameters
    parser.add_argument("--batch_size", type=int, default=8,
                        help="Batch size for training")
    parser.add_argument("--epochs", type=int, default=100,
                        help="Number of training epochs")
    parser.add_argument("--learning_rate", type=float, default=0.001,
                        help="Initial learning rate")
    parser.add_argument("--weight_decay", type=float, default=0.01,
                        help="Weight decay for optimizer")
    parser.add_argument("--clip_grad", type=float, default=1.0,
                        help="Gradient clipping value (0 to disable)")

    # Output parameters
    parser.add_argument("--output_dir", type=str, default="outputs/train",
                        help="Directory to save model checkpoints")
    parser.add_argument("--checkpoint", type=str, default="",
                        help="Path to checkpoint to resume training from")

    # Weights & Biases parameters
    parser.add_argument("--use_wandb", action="store_true",
                        help="Whether to use Weights & Biases for experiment tracking")
    parser.add_argument("--wandb_project", type=str, default="lerobot-predictor",
                        help="W&B project name")
    parser.add_argument("--wandb_run_name", type=str, default="",
                        help="W&B run name (default: predictor_timestamp)")
    parser.add_argument("--wandb_tags", nargs='+', default=[],
                        help="Tags for the W&B run")
    parser.add_argument("--wandb_log_freq", type=int, default=100,
                        help="Frequency of W&B parameter logging")
    parser.add_argument("--wandb_log_batch", action="store_true",
                        help="Whether to log batch-level metrics to W&B")
    parser.add_argument("--wandb_save_model", action="store_true",
                        help="Whether to save the best model checkpoint to W&B")

    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    trained_predictor = train(args)
