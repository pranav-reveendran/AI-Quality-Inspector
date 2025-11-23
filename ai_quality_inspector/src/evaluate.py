"""Evaluation script for anomaly detection models."""

import os
import argparse
from pathlib import Path
import torch
import numpy as np
from tqdm import tqdm
import json

from models.autoencoder import ConvAutoencoder
from models.padim import PaDiM
from utils.data_loader import get_dataloaders, MVTEC_CATEGORIES
from utils.metrics import compute_metrics, compute_pixel_metrics, compute_pro_score
from utils.metrics import plot_roc_curve, plot_pr_curve, find_optimal_threshold
from utils.visualization import plot_score_distribution


def evaluate_autoencoder(
    model: torch.nn.Module,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device
) -> dict:
    """Evaluate autoencoder model."""
    model.eval()

    all_scores = []
    all_labels = []
    all_anomaly_maps = []
    all_masks = []

    print("Running inference on test set...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            images = batch['image'].to(device)
            labels = batch['label'].numpy()
            masks = batch['mask'].numpy()

            # Compute anomaly scores and maps
            scores = model.compute_anomaly_score(images).cpu().numpy()
            anomaly_maps = model.compute_anomaly_map(images).cpu().numpy()

            all_scores.append(scores)
            all_labels.append(labels)
            all_anomaly_maps.append(anomaly_maps)
            all_masks.append(masks)

    # Concatenate results
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)
    all_anomaly_maps = np.concatenate(all_anomaly_maps)
    all_masks = np.concatenate(all_masks)

    return all_scores, all_labels, all_anomaly_maps, all_masks


def evaluate_padim(
    model: PaDiM,
    test_loader: torch.utils.data.DataLoader,
    device: torch.device
) -> dict:
    """Evaluate PaDiM model."""
    model.eval()

    all_scores = []
    all_labels = []
    all_anomaly_maps = []
    all_masks = []

    print("Running inference on test set...")
    with torch.no_grad():
        for batch in tqdm(test_loader):
            images = batch['image'].to(device)
            labels = batch['label'].numpy()
            masks = batch['mask'].numpy()

            # Compute anomaly scores and maps
            scores, anomaly_maps = model.predict(images, return_map=True)

            all_scores.append(scores.cpu().numpy())
            all_labels.append(labels)
            all_anomaly_maps.append(anomaly_maps.cpu().numpy())
            all_masks.append(masks)

    # Concatenate results
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)
    all_anomaly_maps = np.concatenate(all_anomaly_maps)
    all_masks = np.concatenate(all_masks)

    return all_scores, all_labels, all_anomaly_maps, all_masks


def main(args):
    """Main evaluation function."""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load test data
    print(f"\nLoading test data - Category: {args.category}")
    _, test_loader = get_dataloaders(
        root_dir=args.data_dir,
        category=args.category,
        batch_size=args.batch_size,
        image_size=(args.image_size, args.image_size),
        num_workers=args.num_workers,
        augment=False
    )

    print(f"Test samples: {len(test_loader.dataset)}")

    # Load model
    print(f"\nLoading model from {args.model_path}")

    if args.model_type == 'autoencoder':
        checkpoint = torch.load(args.model_path, map_location=device)
        model = ConvAutoencoder(in_channels=3, latent_dim=128, base_channels=32)
        model.load_state_dict(checkpoint['model_state_dict'])
        model = model.to(device)
        model.eval()

        # Evaluate
        all_scores, all_labels, all_anomaly_maps, all_masks = evaluate_autoencoder(
            model, test_loader, device
        )

    elif args.model_type == 'padim':
        import pickle
        with open(args.model_path, 'rb') as f:
            state = pickle.load(f)

        model = PaDiM(
            backbone=state['backbone'],
            d_reduced=state['d_reduced'],
            image_size=state['image_size']
        )
        model = model.to(device)
        model.load(args.model_path)

        # Evaluate
        all_scores, all_labels, all_anomaly_maps, all_masks = evaluate_padim(
            model, test_loader, device
        )

    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    print("\nComputing metrics...")

    # Compute image-level metrics
    image_metrics = compute_metrics(all_labels, all_scores)

    print("\n" + "="*60)
    print("IMAGE-LEVEL METRICS")
    print("="*60)
    print(f"AUC-ROC:     {image_metrics['auroc']:.4f}")
    print(f"AUC-PR:      {image_metrics['auprc']:.4f}")
    print(f"F1 Score:    {image_metrics['f1']:.4f}")
    print(f"Precision:   {image_metrics['precision']:.4f}")
    print(f"Recall:      {image_metrics['recall']:.4f}")
    print(f"Specificity: {image_metrics['specificity']:.4f}")
    print(f"Threshold:   {image_metrics['threshold']:.4f}")
    print(f"\nConfusion Matrix:")
    print(f"  TP: {image_metrics['tp']}, FP: {image_metrics['fp']}")
    print(f"  TN: {image_metrics['tn']}, FN: {image_metrics['fn']}")

    # Compute pixel-level metrics
    # Only compute on anomalous samples
    anomaly_indices = np.where(all_labels == 1)[0]
    if len(anomaly_indices) > 0:
        pixel_metrics = compute_pixel_metrics(
            all_masks[anomaly_indices],
            all_anomaly_maps[anomaly_indices]
        )

        print("\n" + "="*60)
        print("PIXEL-LEVEL METRICS (Defective samples only)")
        print("="*60)
        print(f"Pixel AUC-ROC: {pixel_metrics['pixel_auroc']:.4f}")
        print(f"Pixel AUC-PR:  {pixel_metrics['pixel_auprc']:.4f}")
        print(f"Pixel F1:      {pixel_metrics['pixel_f1']:.4f}")
        print(f"Pixel IoU:     {pixel_metrics['pixel_iou']:.4f}")

        # Compute PRO score
        if args.compute_pro:
            print("\nComputing PRO score...")
            pro_score = compute_pro_score(
                all_masks[anomaly_indices],
                all_anomaly_maps[anomaly_indices]
            )
            print(f"PRO Score:     {pro_score:.4f}")
        else:
            pro_score = None
    else:
        pixel_metrics = None
        pro_score = None
        print("\nNo anomalous samples in test set, skipping pixel-level metrics")

    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save metrics to JSON
    results = {
        'category': args.category,
        'model_type': args.model_type,
        'model_path': str(args.model_path),
        'image_metrics': {k: float(v) if isinstance(v, (np.floating, float)) else int(v)
                         for k, v in image_metrics.items()},
    }

    if pixel_metrics is not None:
        results['pixel_metrics'] = {k: float(v) for k, v in pixel_metrics.items()}

    if pro_score is not None:
        results['pro_score'] = float(pro_score)

    json_path = output_dir / f'metrics_{args.category}.json'
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nMetrics saved to {json_path}")

    # Plot ROC curve
    print("\nGenerating ROC curve...")
    roc_path = output_dir / f'roc_curve_{args.category}.png'
    plot_roc_curve(all_labels, all_scores, save_path=str(roc_path))
    print(f"ROC curve saved to {roc_path}")

    # Plot PR curve
    print("Generating PR curve...")
    pr_path = output_dir / f'pr_curve_{args.category}.png'
    plot_pr_curve(all_labels, all_scores, save_path=str(pr_path))
    print(f"PR curve saved to {pr_path}")

    # Plot score distribution
    print("Generating score distribution...")
    normal_scores = all_scores[all_labels == 0]
    anomaly_scores = all_scores[all_labels == 1]
    dist_path = output_dir / f'score_distribution_{args.category}.png'
    plot_score_distribution(
        normal_scores,
        anomaly_scores,
        threshold=image_metrics['threshold'],
        save_path=str(dist_path)
    )
    print(f"Score distribution saved to {dist_path}")

    print("\nEvaluation complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Evaluate anomaly detection model')

    # Model arguments
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model')
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['autoencoder', 'padim'],
                       help='Model type')

    # Data arguments
    parser.add_argument('--data_dir', type=str, default='data/raw/mvtec_anomaly_detection',
                       help='Path to MVTec AD dataset')
    parser.add_argument('--category', type=str, required=True,
                       choices=MVTEC_CATEGORIES, help='Product category')
    parser.add_argument('--image_size', type=int, default=256,
                       help='Image size')

    # Evaluation arguments
    parser.add_argument('--batch_size', type=int, default=32,
                       help='Batch size')
    parser.add_argument('--num_workers', type=int, default=4,
                       help='Number of data loading workers')
    parser.add_argument('--compute_pro', action='store_true',
                       help='Compute PRO score (slow)')

    # Output arguments
    parser.add_argument('--output_dir', type=str, default='models/evaluation',
                       help='Output directory for results')

    args = parser.parse_args()

    main(args)
