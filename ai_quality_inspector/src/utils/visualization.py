"""Visualization utilities for anomaly detection."""

import cv2
import numpy as np
import matplotlib.pyplot as plt
from matplotlib import cm
from typing import Tuple, Optional
import torch


def generate_heatmap(
    anomaly_map: np.ndarray,
    colormap: int = cv2.COLORMAP_JET,
    normalize: bool = True
) -> np.ndarray:
    """
    Generate heatmap from anomaly map.

    Args:
        anomaly_map: Anomaly score map (H, W)
        colormap: OpenCV colormap
        normalize: Whether to normalize to [0, 255]

    Returns:
        RGB heatmap array (H, W, 3)
    """
    # Ensure 2D array
    if anomaly_map.ndim == 3:
        anomaly_map = anomaly_map.squeeze()

    # Normalize to [0, 255]
    if normalize:
        vmin, vmax = anomaly_map.min(), anomaly_map.max()
        if vmax > vmin:
            anomaly_map = ((anomaly_map - vmin) / (vmax - vmin) * 255).astype(np.uint8)
        else:
            anomaly_map = np.zeros_like(anomaly_map, dtype=np.uint8)
    else:
        anomaly_map = (anomaly_map * 255).astype(np.uint8)

    # Apply colormap
    heatmap = cv2.applyColorMap(anomaly_map, colormap)

    # Convert BGR to RGB
    heatmap = cv2.cvtColor(heatmap, cv2.COLOR_BGR2RGB)

    return heatmap


def overlay_heatmap(
    image: np.ndarray,
    heatmap: np.ndarray,
    alpha: float = 0.5
) -> np.ndarray:
    """
    Overlay heatmap on original image.

    Args:
        image: Original image (H, W, 3) in RGB
        heatmap: Heatmap (H, W, 3) in RGB
        alpha: Transparency of heatmap (0=transparent, 1=opaque)

    Returns:
        Overlayed image
    """
    # Ensure same size
    if image.shape[:2] != heatmap.shape[:2]:
        heatmap = cv2.resize(heatmap, (image.shape[1], image.shape[0]))

    # Ensure uint8
    if image.dtype != np.uint8:
        image = (image * 255).astype(np.uint8)

    # Blend
    overlayed = cv2.addWeighted(image, 1 - alpha, heatmap, alpha, 0)

    return overlayed


def visualize_results(
    image: np.ndarray,
    anomaly_map: np.ndarray,
    mask: Optional[np.ndarray] = None,
    threshold: float = 0.5,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize anomaly detection results.

    Args:
        image: Original image (H, W, 3)
        anomaly_map: Predicted anomaly map (H, W)
        mask: Ground truth mask (H, W), optional
        threshold: Threshold for binary prediction
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    # Create figure
    n_cols = 4 if mask is not None else 3
    fig, axes = plt.subplots(1, n_cols, figsize=(5*n_cols, 5))

    # Original image
    axes[0].imshow(image)
    axes[0].set_title('Original Image', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Anomaly map heatmap
    heatmap = generate_heatmap(anomaly_map)
    axes[1].imshow(heatmap)
    axes[1].set_title('Anomaly Heatmap', fontsize=14, fontweight='bold')
    axes[1].axis('off')

    # Overlay
    overlayed = overlay_heatmap(image, heatmap, alpha=0.5)
    axes[2].imshow(overlayed)
    axes[2].set_title('Overlay', fontsize=14, fontweight='bold')
    axes[2].axis('off')

    # Ground truth mask (if available)
    if mask is not None:
        axes[3].imshow(mask, cmap='gray')
        axes[3].set_title('Ground Truth', fontsize=14, fontweight='bold')
        axes[3].axis('off')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def visualize_batch(
    images: torch.Tensor,
    anomaly_maps: torch.Tensor,
    labels: torch.Tensor,
    scores: np.ndarray,
    masks: Optional[torch.Tensor] = None,
    n_samples: int = 8,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Visualize a batch of predictions.

    Args:
        images: Batch of images (B, C, H, W)
        anomaly_maps: Batch of anomaly maps (B, H, W)
        labels: Batch of labels (B,)
        scores: Batch of anomaly scores (B,)
        masks: Batch of ground truth masks (B, H, W), optional
        n_samples: Number of samples to visualize
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    # Select samples
    n_samples = min(n_samples, images.shape[0])
    indices = np.linspace(0, images.shape[0] - 1, n_samples, dtype=int)

    # Denormalize images
    mean = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)
    images_denorm = images * std + mean
    images_denorm = torch.clamp(images_denorm, 0, 1)

    # Create figure
    n_cols = 3 if masks is None else 4
    fig, axes = plt.subplots(n_samples, n_cols, figsize=(5*n_cols, 5*n_samples))

    if n_samples == 1:
        axes = axes[np.newaxis, :]

    for i, idx in enumerate(indices):
        # Get data
        img = images_denorm[idx].permute(1, 2, 0).cpu().numpy()
        amap = anomaly_maps[idx].cpu().numpy()
        label = labels[idx].item()
        score = scores[idx]

        # Original image
        axes[i, 0].imshow(img)
        title = f"{'Defect' if label == 1 else 'Good'} (Score: {score:.3f})"
        axes[i, 0].set_title(title, fontsize=12, fontweight='bold')
        axes[i, 0].axis('off')

        # Heatmap
        heatmap = generate_heatmap(amap)
        axes[i, 1].imshow(heatmap)
        axes[i, 1].set_title('Anomaly Map', fontsize=12, fontweight='bold')
        axes[i, 1].axis('off')

        # Overlay
        img_uint8 = (img * 255).astype(np.uint8)
        overlayed = overlay_heatmap(img_uint8, heatmap, alpha=0.5)
        axes[i, 2].imshow(overlayed)
        axes[i, 2].set_title('Overlay', fontsize=12, fontweight='bold')
        axes[i, 2].axis('off')

        # Ground truth (if available)
        if masks is not None:
            mask = masks[idx].squeeze().cpu().numpy()
            axes[i, 3].imshow(mask, cmap='gray')
            axes[i, 3].set_title('Ground Truth', fontsize=12, fontweight='bold')
            axes[i, 3].axis('off')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def create_comparison_grid(
    results: dict,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Create a comparison grid of multiple model results.

    Args:
        results: Dictionary with model names as keys and result dicts as values
                 Each result dict should contain 'image', 'anomaly_map', 'score'
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    n_models = len(results)
    model_names = list(results.keys())

    # Get reference image
    ref_image = results[model_names[0]]['image']

    # Create figure
    fig, axes = plt.subplots(1, n_models + 1, figsize=(5*(n_models+1), 5))

    # Original image
    axes[0].imshow(ref_image)
    axes[0].set_title('Original', fontsize=14, fontweight='bold')
    axes[0].axis('off')

    # Model results
    for i, model_name in enumerate(model_names):
        result = results[model_name]
        anomaly_map = result['anomaly_map']
        score = result.get('score', 0.0)

        # Generate overlay
        heatmap = generate_heatmap(anomaly_map)
        overlayed = overlay_heatmap(ref_image, heatmap, alpha=0.5)

        axes[i + 1].imshow(overlayed)
        title = f"{model_name}\nScore: {score:.3f}"
        axes[i + 1].set_title(title, fontsize=14, fontweight='bold')
        axes[i + 1].axis('off')

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_score_distribution(
    normal_scores: np.ndarray,
    anomaly_scores: np.ndarray,
    threshold: Optional[float] = None,
    save_path: Optional[str] = None
) -> plt.Figure:
    """
    Plot distribution of anomaly scores for normal and anomalous samples.

    Args:
        normal_scores: Scores for normal samples
        anomaly_scores: Scores for anomalous samples
        threshold: Decision threshold (optional)
        save_path: Path to save figure

    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    # Plot histograms
    bins = np.linspace(
        min(normal_scores.min(), anomaly_scores.min()),
        max(normal_scores.max(), anomaly_scores.max()),
        50
    )

    ax.hist(normal_scores, bins=bins, alpha=0.6, label='Normal', color='green', edgecolor='black')
    ax.hist(anomaly_scores, bins=bins, alpha=0.6, label='Anomaly', color='red', edgecolor='black')

    # Plot threshold
    if threshold is not None:
        ax.axvline(threshold, color='black', linestyle='--', linewidth=2, label=f'Threshold = {threshold:.3f}')

    ax.set_xlabel('Anomaly Score', fontsize=12)
    ax.set_ylabel('Frequency', fontsize=12)
    ax.set_title('Anomaly Score Distribution', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def save_visualization(
    image_path: str,
    anomaly_map: np.ndarray,
    output_path: str,
    show_overlay: bool = True
):
    """
    Save anomaly visualization to file.

    Args:
        image_path: Path to original image
        anomaly_map: Anomaly map
        output_path: Path to save result
        show_overlay: Whether to show overlay or just heatmap
    """
    # Read original image
    image = cv2.imread(image_path)
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize anomaly map if needed
    if image.shape[:2] != anomaly_map.shape[:2]:
        anomaly_map = cv2.resize(anomaly_map, (image.shape[1], image.shape[0]))

    # Generate heatmap
    heatmap = generate_heatmap(anomaly_map)

    if show_overlay:
        # Create overlay
        result = overlay_heatmap(image, heatmap, alpha=0.5)
    else:
        result = heatmap

    # Save
    result_bgr = cv2.cvtColor(result, cv2.COLOR_RGB2BGR)
    cv2.imwrite(output_path, result_bgr)


if __name__ == "__main__":
    # Test visualization with synthetic data
    np.random.seed(42)

    # Generate synthetic image and anomaly map
    image = np.random.rand(256, 256, 3)
    anomaly_map = np.random.rand(256, 256)
    mask = (anomaly_map > 0.7).astype(float)

    # Test visualization
    fig = visualize_results(image, anomaly_map, mask, save_path='test_viz.png')
    print("Visualization saved to test_viz.png")

    # Test heatmap generation
    heatmap = generate_heatmap(anomaly_map)
    print(f"Heatmap shape: {heatmap.shape}")

    # Test overlay
    overlayed = overlay_heatmap((image * 255).astype(np.uint8), heatmap)
    print(f"Overlay shape: {overlayed.shape}")

    # Test score distribution
    normal_scores = np.random.normal(0.3, 0.1, 100)
    anomaly_scores = np.random.normal(0.7, 0.1, 100)
    fig = plot_score_distribution(normal_scores, anomaly_scores, threshold=0.5)
    print("Score distribution plotted")
