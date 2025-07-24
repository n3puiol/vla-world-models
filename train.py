import os
import random
from datetime import datetime
from omegaconf import DictConfig, OmegaConf
import hydra

import torch
import torch.nn as nn
import torch.optim as optim
from tqdm import tqdm
import wandb

from lerobot.datasets.lerobot_dataset import LeRobotDataset
from lerobot.policies.smolvla.modeling_smolvla import SmolVLAPolicy
from models.ac_predictor import vit_ac_predictor
from utils import encode_dataset, make_prediction, load_checkpoint, save_checkpoint


def load_datasets(cfg):
    """Load datasets based on configuration, supporting both single and multiple datasets"""
    datasets = []
    weights = []

    for dataset_config in cfg['datasets']:
        if isinstance(dataset_config, dict):
            path = dataset_config['path']
            weight = dataset_config.get('weight', 1.0)
        else:
            # Handle case where dataset is just a string
            path = dataset_config
            weight = 1.0

        dataset = LeRobotDataset(path)
        datasets.append(dataset)
        weights.append(weight)
        print(f"Loaded dataset: {path} with weight {weight}")

    return datasets, weights


def create_episode_pool(datasets, weights):
    """Create a weighted pool of episodes from multiple datasets"""
    all_episodes = []
    episode_weights = []

    for dataset, weight in zip(datasets, weights):
        # dataset_episodes = [LeRobotDataset(dataset.repo_id, episodes=[i]) for i in range(1)]
        dataset_episodes = [LeRobotDataset(dataset.repo_id, episodes=[i]) for i in range(dataset.num_episodes)]
        all_episodes.extend(dataset_episodes)
        episode_weights.extend([weight] * len(dataset_episodes))

    return all_episodes, episode_weights


def train(cfg):
    """Train the latent predictor model"""
    # Initialize wandb for experiment tracking
    if cfg.get('use_wandb', False):
        wandb.init(
            project=cfg.get('wandb_project', 'lerobot-predictor'),
            name=cfg.get('wandb_run_name') or f"predictor_{datetime.now().strftime('%Y%m%d_%H%M%S')}",
            config=cfg,
            tags=cfg.get('wandb_tags', [])
        )

    # Setup device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    # Load datasets
    datasets, weights = load_datasets(cfg)

    # Get action dimension from first dataset (assuming all datasets have same action space)
    action_key = None
    sample_keys = list(datasets[0].features.keys())

    for key in sample_keys:
        if "action" in key.lower():
            action_key = key
            break
    if action_key is None:
        raise ValueError(f"Could not find action key in dataset. Available keys: {sample_keys}")

    action_dim = datasets[0].features[action_key]['shape'][0]
    print(f"Using action dimension: {action_dim} from first dataset")

    # Load policy model
    policy = SmolVLAPolicy.from_pretrained(cfg['policy_model']).to(device)
    policy.eval()  # Set to eval mode since we're not training it

    # Initialize predictor model
    predictor = vit_ac_predictor(
        img_size=(cfg['img_height'], cfg['img_width']),
        depth=cfg['predictor_depth'],
        action_embed_dim=action_dim,
        predictor_embed_dim=cfg['embed_dim'],
        patch_size=cfg['patch_size'],
        num_frames=cfg['num_frames']
    ).to(device)

    if cfg.get('use_wandb', False):
        wandb.watch(predictor, log="all", log_freq=cfg.get('wandb_log_freq', 100))

    # Setup optimizer and scheduler
    optimizer = optim.AdamW(predictor.parameters(), lr=cfg['learning_rate'], weight_decay=cfg['weight_decay'])
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', factor=0.5, patience=5)

    # Setup loss function
    def create_loss_function(loss_type):
        """Create loss function based on specified type"""
        if loss_type == "l1":
            return nn.L1Loss()
        elif loss_type == "l2":
            return nn.MSELoss()
        elif loss_type == "cosine":
            # For cosine similarity, we want to minimize 1 - cosine_similarity
            def cosine_loss(pred, target):
                cos_sim = nn.functional.cosine_similarity(pred.view(pred.size(0), -1),
                                                          target.view(target.size(0), -1), dim=1)
                return 1 - cos_sim.mean()

            return cosine_loss
        elif loss_type == "l1_cosine":
            l1_loss = nn.L1Loss()

            def combined_l1_cosine_loss(pred, target):
                l1 = l1_loss(pred, target)
                cos_sim = nn.functional.cosine_similarity(pred.view(pred.size(0), -1),
                                                          target.view(target.size(0), -1), dim=1)
                cosine = 1 - cos_sim.mean()
                return l1 + cosine

            return combined_l1_cosine_loss
        elif loss_type == "l2_cosine":
            l2_loss = nn.MSELoss()

            def combined_l2_cosine_loss(pred, target):
                l2 = l2_loss(pred, target)
                cos_sim = nn.functional.cosine_similarity(pred.view(pred.size(0), -1),
                                                          target.view(target.size(0), -1), dim=1)
                cosine = 1 - cos_sim.mean()
                return l2 + cosine

            return combined_l2_cosine_loss
        else:
            raise ValueError(f"Unknown loss function: {loss_type}")

    criterion = create_loss_function(cfg['loss_function'])
    print(f"Using loss function: {cfg['loss_function']}")

    # Split into episodes for episodic training
    all_episodes, episode_weights = create_episode_pool(datasets, weights)

    # sampled_episodes = random.choices(all_episodes, weights=episode_weights, k=min(1000, len(all_episodes)))
    sampled_episodes = random.choices(all_episodes, weights=episode_weights, k=len(all_episodes))

    # Create validation set (20% of episodes)
    val_split = int(len(sampled_episodes) * 0.8)
    train_episodes = sampled_episodes[:val_split]
    val_episodes = sampled_episodes[val_split:]

    print(f"Training on {len(train_episodes)} episodes, validating on {len(val_episodes)} episodes")

    # Create output directory for checkpoints
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = os.path.join(cfg['output_dir'], f"predictor_{timestamp}")
    os.makedirs(output_dir, exist_ok=True)

    # Training loop
    best_val_loss = float('inf')
    start_epoch = 0

    # Load checkpoint if specified
    if cfg.get('checkpoint') and os.path.exists(cfg['checkpoint']):
        start_epoch, _ = load_checkpoint(predictor, optimizer, cfg['checkpoint'])
        print(f"Loaded checkpoint from {cfg['checkpoint']}, starting from epoch {start_epoch + 1}")

    for epoch in range(start_epoch, cfg['epochs']):
        predictor.train()
        epoch_loss = 0.0
        random.shuffle(train_episodes)

        # Training phase
        with tqdm(total=len(train_episodes), desc=f"Epoch {epoch + 1}/{cfg['epochs']}") as pbar:
            for episode_idx, episode in enumerate(train_episodes):
                episode_loss = 0.0
                last_pred = None

                for encoded, action, state in encode_dataset(episode, policy, device, batch_size=cfg['batch_size']):
                    optimizer.zero_grad()

                    pred, target_encoded, last_pred = make_prediction(predictor, encoded, action, state, last_pred)

                    # Compute loss
                    loss = criterion(pred, target_encoded)

                    # Backpropagation
                    loss.backward()

                    # Gradient clipping
                    if cfg['clip_grad'] > 0:
                        nn.utils.clip_grad_norm_(predictor.parameters(), cfg['clip_grad'])

                    # Update weights
                    optimizer.step()

                    episode_loss += loss.item()

                    # Log batch metrics to wandb if enabled and according to frequency
                    if cfg.get('use_wandb', False) and cfg.get('wandb_log_batch', False):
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

                for encoded, action, state in encode_dataset(episode, policy, device, batch_size=cfg['batch_size']):
                    pred, target_encoded, last_pred = make_prediction(predictor, encoded, action, state, last_pred)

                    # Compute loss
                    loss = criterion(pred, target_encoded)
                    episode_val_loss += loss.item()

                if len(episode) > 0:
                    episode_val_loss /= len(episode)
                    val_loss += episode_val_loss

        avg_val_loss = val_loss / len(val_episodes) if val_episodes else 0
        print(f"Epoch {epoch + 1} validation loss: {avg_val_loss:.4f}")

        # Log epoch metrics to wandb if enabled
        if cfg.get('use_wandb', False):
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
            if cfg.get('use_wandb', False) and cfg.get('wandb_save_model', False):
                wandb.save(best_model_path)

    print(f"Training complete. Best validation loss: {best_val_loss:.4f}")

    # Close wandb run if it was used
    if cfg.get('use_wandb', False):
        wandb.finish()

    return predictor


@hydra.main(config_path="conf", config_name="config")
def main(cfg: DictConfig):
    """Main entry point for the script"""
    # Convert OmegaConf object to a flat dictionary
    args = OmegaConf.to_container(cfg, resolve=True)
    args = {k: v for k, v in args.items()}

    # Print the config for reference
    print("Configuration:")
    for key, value in args.items():
        print(f"  {key}: {value}")

    trained_predictor = train(args)


if __name__ == "__main__":
    main()
