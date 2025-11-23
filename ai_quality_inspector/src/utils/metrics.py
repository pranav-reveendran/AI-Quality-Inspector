"""Evaluation metrics for anomaly detection."""

import numpy as np
import torch
from sklearn.metrics import roc_auc_score, precision_recall_curve, auc, f1_score
from sklearn.metrics import confusion_matrix, roc_curve
from typing import Tuple, Dict
import matplotlib.pyplot as plt


def compute_metrics(
    labels: np.ndarray,
    scores: np.ndarray,
    threshold: float = None
) -> Dict[str, float]:
    """
    Compute image-level anomaly detection metrics.

    Args:
        labels: Ground truth labels (0=normal, 1=anomaly)
        scores: Predicted anomaly scores
        threshold: Optional threshold for binary classification

    Returns:
        Dictionary containing metrics
    """
    # Compute AUC-ROC
    auroc = roc_auc_score(labels, scores)

    # Compute precision-recall curve and AUC-PR
    precision, recall, thresholds = precision_recall_curve(labels, scores)
    auprc = auc(recall, precision)

    # If threshold not provided, use optimal from PR curve
    if threshold is None:
        # Find threshold that maximizes F1
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else thresholds[-1]

    # Compute binary predictions
    predictions = (scores >= threshold).astype(int)

    # Compute F1, precision, recall
    f1 = f1_score(labels, predictions)

    tn, fp, fn, tp = confusion_matrix(labels, predictions).ravel()
    precision_at_threshold = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall_at_threshold = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0

    return {
        'auroc': auroc,
        'auprc': auprc,
        'f1': f1,
        'precision': precision_at_threshold,
        'recall': recall_at_threshold,
        'specificity': specificity,
        'threshold': threshold,
        'tp': int(tp),
        'fp': int(fp),
        'tn': int(tn),
        'fn': int(fn)
    }


def compute_pixel_metrics(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    threshold: float = None
) -> Dict[str, float]:
    """
    Compute pixel-level anomaly detection metrics.

    Args:
        masks: Ground truth masks (0=normal, 1=anomaly)
        anomaly_maps: Predicted anomaly maps
        threshold: Optional threshold for binary classification

    Returns:
        Dictionary containing pixel-level metrics
    """
    # Flatten arrays
    masks_flat = masks.flatten()
    maps_flat = anomaly_maps.flatten()

    # Compute pixel-level AUC
    try:
        pixel_auroc = roc_auc_score(masks_flat, maps_flat)
    except ValueError:
        # Handle case where all masks are 0 or 1
        pixel_auroc = 0.0

    # Compute pixel-level PR curve
    precision, recall, thresholds = precision_recall_curve(masks_flat, maps_flat)
    pixel_auprc = auc(recall, precision)

    # If threshold not provided, use optimal from PR curve
    if threshold is None:
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else thresholds[-1]

    # Compute binary predictions
    predictions = (maps_flat >= threshold).astype(int)

    # Compute pixel-level F1
    pixel_f1 = f1_score(masks_flat, predictions)

    # Compute IoU for anomalous regions
    intersection = np.logical_and(masks_flat, predictions).sum()
    union = np.logical_or(masks_flat, predictions).sum()
    iou = intersection / union if union > 0 else 0

    return {
        'pixel_auroc': pixel_auroc,
        'pixel_auprc': pixel_auprc,
        'pixel_f1': pixel_f1,
        'pixel_iou': iou,
        'threshold': threshold
    }


def compute_pro_score(
    masks: np.ndarray,
    anomaly_maps: np.ndarray,
    num_thresholds: int = 100
) -> float:
    """
    Compute Per-Region Overlap (PRO) score.

    PRO measures the overlap between predicted anomaly regions and
    ground truth regions, averaged across different thresholds.

    Args:
        masks: Ground truth masks (H, W) or (N, H, W)
        anomaly_maps: Predicted anomaly maps
        num_thresholds: Number of thresholds to evaluate

    Returns:
        PRO score (higher is better)
    """
    from skimage import measure

    if masks.ndim == 2:
        masks = masks[np.newaxis, ...]
        anomaly_maps = anomaly_maps[np.newaxis, ...]

    pros = []
    thresholds = np.linspace(anomaly_maps.min(), anomaly_maps.max(), num_thresholds)

    for threshold in thresholds:
        for mask, amap in zip(masks, anomaly_maps):
            # Skip images without anomalies
            if mask.sum() == 0:
                continue

            # Get connected components in ground truth
            labeled_mask = measure.label(mask > 0.5)
            num_regions = labeled_mask.max()

            if num_regions == 0:
                continue

            # Compute overlap for each region
            overlaps = []
            binary_pred = (amap >= threshold).astype(float)

            for region_id in range(1, num_regions + 1):
                region_mask = (labeled_mask == region_id)
                region_area = region_mask.sum()

                if region_area == 0:
                    continue

                # Compute overlap
                overlap = (region_mask * binary_pred).sum() / region_area
                overlaps.append(overlap)

            if overlaps:
                pros.append(np.mean(overlaps))

    return np.mean(pros) if pros else 0.0


def plot_roc_curve(
    labels: np.ndarray,
    scores: np.ndarray,
    save_path: str = None
) -> plt.Figure:
    """
    Plot ROC curve.

    Args:
        labels: Ground truth labels
        scores: Predicted scores
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    fpr, tpr, _ = roc_curve(labels, scores)
    auroc = roc_auc_score(labels, scores)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(fpr, tpr, linewidth=2, label=f'AUC-ROC = {auroc:.4f}')
    ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random')
    ax.set_xlabel('False Positive Rate', fontsize=12)
    ax.set_ylabel('True Positive Rate', fontsize=12)
    ax.set_title('ROC Curve', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def plot_pr_curve(
    labels: np.ndarray,
    scores: np.ndarray,
    save_path: str = None
) -> plt.Figure:
    """
    Plot Precision-Recall curve.

    Args:
        labels: Ground truth labels
        scores: Predicted scores
        save_path: Optional path to save figure

    Returns:
        Matplotlib figure
    """
    precision, recall, _ = precision_recall_curve(labels, scores)
    auprc = auc(recall, precision)

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.plot(recall, precision, linewidth=2, label=f'AUC-PR = {auprc:.4f}')
    ax.set_xlabel('Recall', fontsize=12)
    ax.set_ylabel('Precision', fontsize=12)
    ax.set_title('Precision-Recall Curve', fontsize=14, fontweight='bold')
    ax.legend(fontsize=11)
    ax.grid(alpha=0.3)

    if save_path:
        fig.savefig(save_path, dpi=300, bbox_inches='tight')

    return fig


def find_optimal_threshold(
    labels: np.ndarray,
    scores: np.ndarray,
    metric: str = 'f1'
) -> Tuple[float, float]:
    """
    Find optimal threshold based on a metric.

    Args:
        labels: Ground truth labels
        scores: Predicted scores
        metric: 'f1', 'precision', or 'recall'

    Returns:
        Tuple of (optimal_threshold, metric_value)
    """
    precision, recall, thresholds = precision_recall_curve(labels, scores)

    if metric == 'f1':
        f1_scores = 2 * (precision * recall) / (precision + recall + 1e-10)
        optimal_idx = np.argmax(f1_scores)
        optimal_value = f1_scores[optimal_idx]
    elif metric == 'precision':
        optimal_idx = np.argmax(precision)
        optimal_value = precision[optimal_idx]
    elif metric == 'recall':
        optimal_idx = np.argmax(recall)
        optimal_value = recall[optimal_idx]
    else:
        raise ValueError(f"Unknown metric: {metric}")

    optimal_threshold = thresholds[optimal_idx] if optimal_idx < len(thresholds) else thresholds[-1]

    return optimal_threshold, optimal_value


if __name__ == "__main__":
    # Test metrics with synthetic data
    np.random.seed(42)

    # Generate synthetic labels and scores
    n_samples = 100
    labels = np.random.randint(0, 2, n_samples)
    scores = np.random.rand(n_samples)

    # Compute metrics
    metrics = compute_metrics(labels, scores)

    print("Image-level metrics:")
    for key, value in metrics.items():
        print(f"  {key}: {value}")

    # Generate synthetic pixel-level data
    masks = np.random.randint(0, 2, (10, 256, 256))
    anomaly_maps = np.random.rand(10, 256, 256)

    pixel_metrics = compute_pixel_metrics(masks, anomaly_maps)

    print("\nPixel-level metrics:")
    for key, value in pixel_metrics.items():
        print(f"  {key}: {value}")

    # Compute PRO score
    pro = compute_pro_score(masks, anomaly_maps)
    print(f"\nPRO score: {pro:.4f}")
