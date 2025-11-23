"""Example usage of AI Quality Inspector."""

import sys
from pathlib import Path

# Add parent directory to path
sys.path.append(str(Path(__file__).parent.parent))

import torch
import numpy as np
from ai_quality_inspector.src.models.autoencoder import ConvAutoencoder
from ai_quality_inspector.src.utils.data_loader import preprocess_image, get_dataloaders
from ai_quality_inspector.src.utils.visualization import visualize_results
from ai_quality_inspector.src.utils.metrics import compute_metrics


def example_1_single_image_inference():
    """Example 1: Inference on a single image."""
    print("="*60)
    print("Example 1: Single Image Inference")
    print("="*60)

    # Configuration
    model_path = "models/checkpoints/autoencoder_bottle.pth"
    image_path = "data/raw/mvtec_anomaly_detection/bottle/test/broken_large/000.png"

    # Check if files exist
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        print("Please train a model first.")
        return

    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        print("Please download the MVTec AD dataset first.")
        return

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"\nLoading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model = ConvAutoencoder(in_channels=3, latent_dim=128, base_channels=32)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Load and preprocess image
    print(f"Loading image from {image_path}")
    image_tensor, original_image = preprocess_image(
        image_path,
        image_size=(256, 256),
        return_original=True
    )
    image_tensor = image_tensor.to(device)

    # Run inference
    print("Running inference...")
    with torch.no_grad():
        anomaly_score = model.compute_anomaly_score(image_tensor).item()
        anomaly_map = model.compute_anomaly_map(image_tensor).squeeze().cpu().numpy()

    print(f"\nAnomaly Score: {anomaly_score:.4f}")
    print(f"Anomaly Map Shape: {anomaly_map.shape}")

    # Visualize results
    import cv2
    original_rgb = cv2.cvtColor(original_image, cv2.COLOR_BGR2RGB)

    fig = visualize_results(
        original_rgb,
        anomaly_map,
        threshold=0.5,
        save_path="data/outputs/example_1_result.png"
    )

    print("\nVisualization saved to: data/outputs/example_1_result.png")
    print()


def example_2_batch_evaluation():
    """Example 2: Evaluate on test set."""
    print("="*60)
    print("Example 2: Batch Evaluation")
    print("="*60)

    # Configuration
    model_path = "models/checkpoints/autoencoder_bottle.pth"
    data_dir = "data/raw/mvtec_anomaly_detection"
    category = "bottle"

    # Check if files exist
    if not Path(model_path).exists():
        print(f"Model not found: {model_path}")
        return

    if not Path(data_dir).exists():
        print(f"Dataset not found: {data_dir}")
        return

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load model
    print(f"\nLoading model from {model_path}")
    checkpoint = torch.load(model_path, map_location=device)
    model = ConvAutoencoder(in_channels=3, latent_dim=128, base_channels=32)
    model.load_state_dict(checkpoint['model_state_dict'])
    model = model.to(device)
    model.eval()

    # Load test data
    print(f"Loading test data for category: {category}")
    _, test_loader = get_dataloaders(
        root_dir=data_dir,
        category=category,
        batch_size=8,
        image_size=(256, 256),
        num_workers=4,
        augment=False
    )

    print(f"Test samples: {len(test_loader.dataset)}")

    # Run inference on test set
    print("\nRunning inference on test set...")
    all_scores = []
    all_labels = []

    with torch.no_grad():
        for batch_idx, batch in enumerate(test_loader):
            images = batch['image'].to(device)
            labels = batch['label'].numpy()

            # Compute anomaly scores
            scores = model.compute_anomaly_score(images).cpu().numpy()

            all_scores.append(scores)
            all_labels.append(labels)

            if batch_idx == 0:
                print(f"  Batch 0 - Scores: {scores}")
                print(f"  Batch 0 - Labels: {labels}")

    # Concatenate results
    all_scores = np.concatenate(all_scores)
    all_labels = np.concatenate(all_labels)

    # Compute metrics
    print("\nComputing metrics...")
    metrics = compute_metrics(all_labels, all_scores)

    print("\nResults:")
    print(f"  AUC-ROC: {metrics['auroc']:.4f}")
    print(f"  AUC-PR:  {metrics['auprc']:.4f}")
    print(f"  F1:      {metrics['f1']:.4f}")
    print(f"  Threshold: {metrics['threshold']:.4f}")
    print()


def example_3_api_client():
    """Example 3: Using the API client."""
    print("="*60)
    print("Example 3: API Client Usage")
    print("="*60)

    import requests

    # API configuration
    api_url = "http://localhost:8000"
    image_path = "data/raw/mvtec_anomaly_detection/bottle/test/broken_large/000.png"

    # Check if image exists
    if not Path(image_path).exists():
        print(f"Image not found: {image_path}")
        return

    print(f"API URL: {api_url}")

    # Check API health
    print("\nChecking API health...")
    try:
        response = requests.get(f"{api_url}/health")
        if response.status_code == 200:
            print("API is healthy!")
            print(f"Response: {response.json()}")
        else:
            print(f"API health check failed: {response.status_code}")
            return
    except Exception as e:
        print(f"Error connecting to API: {e}")
        print("Make sure the API is running: python -m ai_quality_inspector.src.api")
        return

    # Upload image for inspection
    print(f"\nUploading image: {image_path}")

    with open(image_path, 'rb') as f:
        files = {'file': f}
        data = {
            'category': 'bottle',
            'model_type': 'autoencoder',
            'threshold': 0.5
        }

        response = requests.post(f"{api_url}/inspect", files=files, data=data)

    if response.status_code == 200:
        result = response.json()
        print("\nInspection Result:")
        print(f"  Defect: {result['defect']}")
        print(f"  Score: {result['score']:.4f}")
        print(f"  Processing Time: {result['processing_time_ms']:.1f} ms")
        print(f"  Anomaly Map: {result['anomaly_map_path']}")
    else:
        print(f"Error: {response.status_code}")
        print(response.text)

    print()


def example_4_train_padim():
    """Example 4: Training PaDiM model."""
    print("="*60)
    print("Example 4: Training PaDiM")
    print("="*60)

    from ai_quality_inspector.src.models.padim import PaDiM
    from ai_quality_inspector.src.utils.data_loader import get_dataloaders

    # Configuration
    data_dir = "data/raw/mvtec_anomaly_detection"
    category = "bottle"
    output_path = f"models/checkpoints/padim_{category}.pkl"

    if not Path(data_dir).exists():
        print(f"Dataset not found: {data_dir}")
        return

    # Setup device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")

    # Load data
    print(f"\nLoading training data for category: {category}")
    train_loader, _ = get_dataloaders(
        root_dir=data_dir,
        category=category,
        batch_size=32,
        image_size=(256, 256),
        num_workers=4,
        augment=False
    )

    print(f"Train samples: {len(train_loader.dataset)}")

    # Create model
    print("\nCreating PaDiM model...")
    model = PaDiM(
        backbone='resnet18',
        d_reduced=100,
        image_size=256
    )
    model = model.to(device)

    # Train (fit Gaussian distributions)
    print("\nFitting Gaussian distributions...")
    model.fit(train_loader)

    # Save model
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    model.save(output_path)

    print(f"\nModel saved to: {output_path}")
    print()


if __name__ == "__main__":
    print("\n" + "="*60)
    print("AI Quality Inspector - Example Usage")
    print("="*60)
    print("\nAvailable examples:")
    print("1. Single image inference")
    print("2. Batch evaluation")
    print("3. API client usage")
    print("4. Train PaDiM model")
    print()

    choice = input("Select example (1-4) or 'all' to run all: ").strip()

    if choice == '1':
        example_1_single_image_inference()
    elif choice == '2':
        example_2_batch_evaluation()
    elif choice == '3':
        example_3_api_client()
    elif choice == '4':
        example_4_train_padim()
    elif choice.lower() == 'all':
        example_1_single_image_inference()
        example_2_batch_evaluation()
        example_3_api_client()
        example_4_train_padim()
    else:
        print("Invalid choice. Please run again and select 1-4 or 'all'.")

    print("\nDone!")
