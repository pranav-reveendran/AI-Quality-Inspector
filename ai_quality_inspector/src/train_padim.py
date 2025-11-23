"""Training script for PaDiM model."""

import os
import argparse
from pathlib import Path
import torch

from models.padim import PaDiM
from utils.data_loader import get_dataloaders, MVTEC_CATEGORIES


def train(args):
    """Train PaDiM model."""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print(f"\nLoading MVTec AD dataset - Category: {args.category}")
    train_loader, _ = get_dataloaders(
        root_dir=args.data_dir,
        category=args.category,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        num_workers=args.num_workers,
        augment=False  # No augmentation for PaDiM
    )

    print(f"Train samples: {len(train_loader.dataset)}")

    # Create model
    print(f"\nCreating PaDiM model with backbone: {args.backbone}")
    model = PaDiM(
        backbone=args.backbone,
        d_reduced=args.d_reduced,
        image_size=args.image_size
    )
    model = model.to(device)

    # Train (fit Gaussian distributions)
    print("\nFitting Gaussian distributions to training data...")
    model.fit(train_loader)

    # Save model
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / f'padim_{args.category}.pkl'
    model.save(str(model_path))

    print(f"\nModel saved to {model_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Train PaDiM model')

    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data/raw/mvtec_anomaly_detection',
                       help='Path to MVTec AD dataset')
    parser.add_argument('--category', type=str, default='bottle',
                       choices=MVTEC_CATEGORIES, help='Product category')
    parser.add_argument('--image_size', type=int, default=256,
                       help='Image size')

    # Model arguments
    parser.add_argument('--backbone', type=str, default='wide_resnet50_2',
                       choices=['resnet18', 'resnet50', 'wide_resnet50_2'],
                       help='Backbone architecture')
    parser.add_argument('--d_reduced', type=int, default=100,
                       help='Reduced feature dimension (None for no reduction)')

    # Training arguments
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--output_dir', type=str, default='models/checkpoints',
                       help='Output directory')

    args = parser.parse_args()

    train(args)
