"""Training script for Convolutional Autoencoder."""

import os
import argparse
from pathlib import Path
from datetime import datetime
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm
import numpy as np
import matplotlib.pyplot as plt

from models.autoencoder import ConvAutoencoder, ConvAutoencoderWithSkipConnections
from utils.data_loader import get_dataloaders, MVTEC_CATEGORIES
from utils.visualization import visualize_batch


def train_epoch(
    model: nn.Module,
    train_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    optimizer: optim.Optimizer,
    device: torch.device,
    epoch: int
) -> float:
    """Train for one epoch."""
    model.train()
    total_loss = 0.0
    num_batches = 0

    pbar = tqdm(train_loader, desc=f'Epoch {epoch} [Train]')
    for batch in pbar:
        images = batch['image'].to(device)

        # Forward pass
        reconstructed = model(images)

        # Compute loss
        loss = criterion(reconstructed, images)

        # Backward pass
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # Update metrics
        total_loss += loss.item()
        num_batches += 1

        # Update progress bar
        pbar.set_postfix({'loss': f'{loss.item():.6f}'})

    avg_loss = total_loss / num_batches
    return avg_loss


def validate_epoch(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    criterion: nn.Module,
    device: torch.device,
    epoch: int
) -> float:
    """Validate for one epoch."""
    model.eval()
    total_loss = 0.0
    num_batches = 0

    with torch.no_grad():
        pbar = tqdm(val_loader, desc=f'Epoch {epoch} [Val]')
        for batch in pbar:
            images = batch['image'].to(device)

            # Forward pass
            reconstructed = model(images)

            # Compute loss
            loss = criterion(reconstructed, images)

            # Update metrics
            total_loss += loss.item()
            num_batches += 1

            # Update progress bar
            pbar.set_postfix({'loss': f'{loss.item():.6f}'})

    avg_loss = total_loss / num_batches
    return avg_loss


def save_checkpoint(
    model: nn.Module,
    optimizer: optim.Optimizer,
    epoch: int,
    loss: float,
    save_path: str,
    is_best: bool = False
):
    """Save model checkpoint."""
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'loss': loss
    }

    torch.save(checkpoint, save_path)

    if is_best:
        best_path = save_path.replace('.pth', '_best.pth')
        torch.save(checkpoint, best_path)


def visualize_reconstructions(
    model: nn.Module,
    val_loader: torch.utils.data.DataLoader,
    device: torch.device,
    save_dir: str,
    epoch: int
):
    """Visualize reconstructions."""
    model.eval()

    # Get a batch
    batch = next(iter(val_loader))
    images = batch['image'].to(device)

    with torch.no_grad():
        reconstructed = model(images)

        # Denormalize
        mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1).to(device)
        std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1).to(device)

        images_denorm = images * std + mean
        reconstructed_denorm = reconstructed * std + mean

        images_denorm = torch.clamp(images_denorm, 0, 1)
        reconstructed_denorm = torch.clamp(reconstructed_denorm, 0, 1)

    # Create visualization
    n_samples = min(8, images.shape[0])
    fig, axes = plt.subplots(2, n_samples, figsize=(2*n_samples, 4))

    for i in range(n_samples):
        # Original
        img = images_denorm[i].permute(1, 2, 0).cpu().numpy()
        axes[0, i].imshow(img)
        axes[0, i].axis('off')
        if i == 0:
            axes[0, i].set_title('Original', fontsize=10)

        # Reconstructed
        rec = reconstructed_denorm[i].permute(1, 2, 0).cpu().numpy()
        axes[1, i].imshow(rec)
        axes[1, i].axis('off')
        if i == 0:
            axes[1, i].set_title('Reconstructed', fontsize=10)

    plt.tight_layout()
    save_path = os.path.join(save_dir, f'reconstruction_epoch_{epoch:03d}.png')
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()


def train(args):
    """Main training function."""
    # Set random seed
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    # Create directories
    timestamp = datetime.now().strftime('%Y%m%d_%H%M%S')
    exp_name = f"{args.category}_{timestamp}"
    exp_dir = Path(args.output_dir) / exp_name

    checkpoint_dir = exp_dir / 'checkpoints'
    log_dir = exp_dir / 'logs'
    vis_dir = exp_dir / 'visualizations'

    checkpoint_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)
    vis_dir.mkdir(parents=True, exist_ok=True)

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print(f"\nLoading MVTec AD dataset - Category: {args.category}")
    train_loader, val_loader = get_dataloaders(
        root_dir=args.data_dir,
        category=args.category,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        num_workers=args.num_workers,
        augment=args.augment
    )

    print(f"Train samples: {len(train_loader.dataset)}")
    print(f"Val samples: {len(val_loader.dataset)}")

    # Create model
    print(f"\nCreating model: {args.model_type}")
    if args.model_type == 'autoencoder':
        model = ConvAutoencoder(
            in_channels=3,
            latent_dim=args.latent_dim,
            base_channels=args.base_channels
        )
    elif args.model_type == 'autoencoder_skip':
        model = ConvAutoencoderWithSkipConnections(
            in_channels=3,
            latent_dim=args.latent_dim,
            base_channels=args.base_channels
        )
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    model = model.to(device)

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"Model parameters: {n_params:,}")

    # Setup loss and optimizer
    criterion = nn.MSELoss()

    if args.optimizer == 'adam':
        optimizer = optim.Adam(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    elif args.optimizer == 'adamw':
        optimizer = optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    else:
        raise ValueError(f"Unknown optimizer: {args.optimizer}")

    # Setup learning rate scheduler
    if args.scheduler == 'step':
        scheduler = optim.lr_scheduler.StepLR(
            optimizer, step_size=args.lr_step, gamma=args.lr_gamma
        )
    elif args.scheduler == 'cosine':
        scheduler = optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=args.epochs, eta_min=args.lr * 0.01
        )
    else:
        scheduler = None

    # Setup tensorboard
    writer = SummaryWriter(log_dir=log_dir)

    # Training loop
    print(f"\nStarting training for {args.epochs} epochs...")
    best_val_loss = float('inf')

    for epoch in range(1, args.epochs + 1):
        # Train
        train_loss = train_epoch(model, train_loader, criterion, optimizer, device, epoch)

        # Validate
        val_loss = validate_epoch(model, val_loader, criterion, device, epoch)

        # Update learning rate
        if scheduler is not None:
            scheduler.step()

        # Log metrics
        writer.add_scalar('Loss/train', train_loss, epoch)
        writer.add_scalar('Loss/val', val_loss, epoch)
        writer.add_scalar('LR', optimizer.param_groups[0]['lr'], epoch)

        print(f"Epoch {epoch}/{args.epochs} - Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}")

        # Save checkpoint
        if epoch % args.save_interval == 0:
            checkpoint_path = checkpoint_dir / f'checkpoint_epoch_{epoch:03d}.pth'
            save_checkpoint(model, optimizer, epoch, val_loss, str(checkpoint_path))

        # Save best model
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_checkpoint_path = checkpoint_dir / 'checkpoint_best.pth'
            save_checkpoint(model, optimizer, epoch, val_loss, str(best_checkpoint_path), is_best=True)
            print(f"  -> Best model saved (val_loss: {val_loss:.6f})")

        # Visualize reconstructions
        if epoch % args.vis_interval == 0:
            visualize_reconstructions(model, val_loader, device, str(vis_dir), epoch)

    # Save final model
    final_checkpoint_path = checkpoint_dir / 'checkpoint_final.pth'
    save_checkpoint(model, optimizer, args.epochs, val_loss, str(final_checkpoint_path))

    writer.close()
    print(f"\nTraining complete! Results saved to {exp_dir}")
    print(f"Best validation loss: {best_val_loss:.6f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train Convolutional Autoencoder')

    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data/raw/mvtec_anomaly_detection',
                       help='Path to MVTec AD dataset')
    parser.add_argument('--category', type=str, default='bottle',
                       choices=MVTEC_CATEGORIES, help='Product category')
    parser.add_argument('--image_size', type=int, default=256,
                       help='Image size')

    # Model arguments
    parser.add_argument('--model_type', type=str, default='autoencoder',
                       choices=['autoencoder', 'autoencoder_skip'],
                       help='Model architecture')
    parser.add_argument('--latent_dim', type=int, default=128,
                       help='Latent dimension')
    parser.add_argument('--base_channels', type=int, default=32,
                       help='Base number of channels')

    # Training arguments
    parser.add_argument('--epochs', type=int, default=100,
                       help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-3,
                       help='Learning rate')
    parser.add_argument('--weight_decay', type=float, default=1e-5,
                       help='Weight decay')
    parser.add_argument('--optimizer', type=str, default='adam',
                       choices=['adam', 'adamw'],
                       help='Optimizer')
    parser.add_argument('--scheduler', type=str, default='cosine',
                       choices=['step', 'cosine', 'none'],
                       help='Learning rate scheduler')
    parser.add_argument('--lr_step', type=int, default=30,
                       help='LR step size for StepLR')
    parser.add_argument('--lr_gamma', type=float, default=0.1,
                       help='LR gamma for StepLR')

    # Data augmentation
    parser.add_argument('--augment', action='store_true', default=True,
                       help='Use data augmentation')
    parser.add_argument('--no_augment', dest='augment', action='store_false',
                       help='Disable data augmentation')

    # System arguments
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--seed', type=int, default=42,
                       help='Random seed')
    parser.add_argument('--output_dir', type=str, default='models/experiments',
                       help='Output directory')
    parser.add_argument('--save_interval', type=int, default=10,
                       help='Checkpoint save interval')
    parser.add_argument('--vis_interval', type=int, default=5,
                       help='Visualization interval')

    args = parser.parse_args()

    train(args)
