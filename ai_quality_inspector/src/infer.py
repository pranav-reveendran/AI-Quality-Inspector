"""Inference script for anomaly detection."""

import os
import argparse
from pathlib import Path
import torch
import cv2
import numpy as np
from datetime import datetime

from models.autoencoder import ConvAutoencoder, ConvAutoencoderWithSkipConnections
from models.padim import PaDiM
from utils.data_loader import preprocess_image
from utils.visualization import generate_heatmap, overlay_heatmap, save_visualization


def load_autoencoder(checkpoint_path: str, device: torch.device) -> torch.nn.Module:
    """Load trained autoencoder model."""
    # Load checkpoint
    checkpoint = torch.load(checkpoint_path, map_location=device)

    # Create model (you may need to adjust these parameters based on your training)
    model = ConvAutoencoder(in_channels=3, latent_dim=128, base_channels=32)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    return model


def load_padim(model_path: str, device: torch.device) -> PaDiM:
    """Load trained PaDiM model."""
    import pickle

    # Load model state
    with open(model_path, 'rb') as f:
        state = pickle.load(f)

    # Create model
    model = PaDiM(
        backbone=state['backbone'],
        d_reduced=state['d_reduced'],
        image_size=state['image_size']
    )
    model = model.to(device)
    model.load(model_path)

    return model


def infer_autoencoder(
    model: torch.nn.Module,
    image_tensor: torch.Tensor,
    device: torch.device
) -> tuple:
    """
    Run inference with autoencoder.

    Returns:
        Tuple of (anomaly_score, anomaly_map)
    """
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        # Compute anomaly score and map
        anomaly_score = model.compute_anomaly_score(image_tensor).item()
        anomaly_map = model.compute_anomaly_map(image_tensor).squeeze().cpu().numpy()

    return anomaly_score, anomaly_map


def infer_padim(
    model: PaDiM,
    image_tensor: torch.Tensor,
    device: torch.device
) -> tuple:
    """
    Run inference with PaDiM.

    Returns:
        Tuple of (anomaly_score, anomaly_map)
    """
    image_tensor = image_tensor.to(device)

    with torch.no_grad():
        scores, anomaly_maps = model.predict(image_tensor, return_map=True)
        anomaly_score = scores[0].item()
        anomaly_map = anomaly_maps[0].cpu().numpy()

    return anomaly_score, anomaly_map


def main(args):
    """Main inference function."""
    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"\nLoading model from {args.model_path}")

    if args.model_type == 'autoencoder':
        model = load_autoencoder(args.model_path, device)
    elif args.model_type == 'padim':
        model = load_padim(args.model_path, device)
    else:
        raise ValueError(f"Unknown model type: {args.model_type}")

    print("Model loaded successfully!")

    # Load and preprocess image
    print(f"\nLoading image from {args.image_path}")
    image_tensor, original_image = preprocess_image(
        args.image_path,
        image_size=(args.image_size, args.image_size),
        return_original=True
    )

    # Run inference
    print("Running inference...")
    if args.model_type == 'autoencoder':
        anomaly_score, anomaly_map = infer_autoencoder(model, image_tensor, device)
    elif args.model_type == 'padim':
        anomaly_score, anomaly_map = infer_padim(model, image_tensor, device)

    print(f"\nAnomaly Score: {anomaly_score:.4f}")

    # Determine if defect
    is_defect = anomaly_score > args.threshold
    print(f"Defect Detected: {'YES' if is_defect else 'NO'} (threshold: {args.threshold})")

    # Generate visualization
    print("\nGenerating visualization...")

    # Read original image
    original_bgr = cv2.imread(args.image_path)
    original_rgb = cv2.cvtColor(original_bgr, cv2.COLOR_BGR2RGB)

    # Resize anomaly map to match original image
    if original_rgb.shape[:2] != anomaly_map.shape:
        anomaly_map = cv2.resize(anomaly_map, (original_rgb.shape[1], original_rgb.shape[0]))

    # Generate heatmap
    heatmap = generate_heatmap(anomaly_map, normalize=True)

    # Create overlay
    overlayed = overlay_heatmap(original_rgb, heatmap, alpha=args.alpha)

    # Create output directory if needed
    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    # Save visualization
    if args.save_separate:
        # Save separate files
        base_path = output_path.stem
        ext = output_path.suffix
        output_dir = output_path.parent

        # Save overlay
        overlay_bgr = cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR)
        overlay_path = output_dir / f"{base_path}_overlay{ext}"
        cv2.imwrite(str(overlay_path), overlay_bgr)
        print(f"Overlay saved to {overlay_path}")

        # Save heatmap
        heatmap_bgr = cv2.cvtColor(heatmap, cv2.COLOR_RGB2BGR)
        heatmap_path = output_dir / f"{base_path}_heatmap{ext}"
        cv2.imwrite(str(heatmap_path), heatmap_bgr)
        print(f"Heatmap saved to {heatmap_path}")

        # Save combined visualization
        import matplotlib.pyplot as plt
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))

        axes[0].imshow(original_rgb)
        axes[0].set_title('Original Image', fontsize=14)
        axes[0].axis('off')

        axes[1].imshow(heatmap)
        axes[1].set_title(f'Anomaly Heatmap\nScore: {anomaly_score:.4f}', fontsize=14)
        axes[1].axis('off')

        axes[2].imshow(overlayed)
        axes[2].set_title(f'Overlay\nDefect: {"YES" if is_defect else "NO"}', fontsize=14)
        axes[2].axis('off')

        plt.tight_layout()
        combined_path = output_dir / f"{base_path}_combined{ext}"
        plt.savefig(str(combined_path), dpi=150, bbox_inches='tight')
        plt.close()
        print(f"Combined visualization saved to {combined_path}")

    else:
        # Save only overlay
        overlay_bgr = cv2.cvtColor(overlayed, cv2.COLOR_RGB2BGR)
        cv2.imwrite(str(output_path), overlay_bgr)
        print(f"Result saved to {output_path}")

    # Save results as JSON if requested
    if args.save_json:
        import json

        results = {
            'image_path': str(args.image_path),
            'model_type': args.model_type,
            'model_path': str(args.model_path),
            'anomaly_score': float(anomaly_score),
            'threshold': float(args.threshold),
            'is_defect': bool(is_defect),
            'timestamp': datetime.now().isoformat()
        }

        json_path = output_path.parent / f"{output_path.stem}_results.json"
        with open(json_path, 'w') as f:
            json.dump(results, f, indent=2)

        print(f"Results saved to {json_path}")

    print("\nInference complete!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description='Anomaly detection inference')

    # Model arguments
    parser.add_argument('--model_path', type=str, required=True,
                       help='Path to trained model checkpoint')
    parser.add_argument('--model_type', type=str, required=True,
                       choices=['autoencoder', 'padim'],
                       help='Model type')

    # Input/Output arguments
    parser.add_argument('--image_path', type=str, required=True,
                       help='Path to input image')
    parser.add_argument('--output_path', type=str, default='data/outputs/result.png',
                       help='Path to save result')
    parser.add_argument('--image_size', type=int, default=256,
                       help='Image size for model input')

    # Inference arguments
    parser.add_argument('--threshold', type=float, default=0.5,
                       help='Anomaly score threshold')
    parser.add_argument('--alpha', type=float, default=0.5,
                       help='Overlay transparency (0=transparent, 1=opaque)')

    # Output options
    parser.add_argument('--save_separate', action='store_true',
                       help='Save heatmap and overlay as separate files')
    parser.add_argument('--save_json', action='store_true',
                       help='Save results as JSON file')

    args = parser.parse_args()

    main(args)
