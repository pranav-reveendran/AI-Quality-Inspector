"""PatchCore: Simplified implementation for anomaly detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional
from torchvision.models import wide_resnet50_2
from sklearn.neighbors import NearestNeighbors
from scipy.ndimage import gaussian_filter
import pickle
import cv2


class PatchCore(nn.Module):
    """
    PatchCore: Towards Total Recall in Industrial Anomaly Detection.

    Uses a pretrained network to extract patch features from normal samples,
    stores them in a memory bank, and detects anomalies based on distance
    to nearest normal patches.

    Args:
        backbone: Backbone architecture
        image_size: Input image size
        f_coreset: Fraction of patches to keep in coreset (0.1 = 10%)
    """

    def __init__(
        self,
        backbone: str = 'wide_resnet50_2',
        image_size: int = 256,
        f_coreset: float = 0.1
    ):
        super(PatchCore, self).__init__()

        self.backbone_name = backbone
        self.image_size = image_size
        self.f_coreset = f_coreset

        # Load pretrained backbone
        if backbone == 'wide_resnet50_2':
            self.backbone = wide_resnet50_2(pretrained=True)
        else:
            raise ValueError(f"Backbone {backbone} not supported yet")

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbone.eval()

        # Feature extractor
        self.feature_extractor = PatchCoreFeatureExtractor(self.backbone)

        # Memory bank (will be populated during training)
        self.memory_bank = None
        self.memory_bank_model = None

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract patch features.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Features tensor (B, D, H', W')
        """
        with torch.no_grad():
            features = self.feature_extractor(x)
        return features

    def fit(self, train_loader: torch.utils.data.DataLoader):
        """
        Build memory bank from training data.

        Args:
            train_loader: DataLoader for training data (normal samples only)
        """
        self.eval()
        device = next(self.parameters()).device

        # Extract features from all training samples
        all_features = []

        print("Extracting features from training data...")
        for batch_idx, batch in enumerate(train_loader):
            images = batch['image'].to(device)
            features = self.extract_features(images)  # (B, D, H, W)

            # Reshape to (B*H*W, D)
            B, D, H, W = features.shape
            features = features.permute(0, 2, 3, 1).reshape(-1, D)

            all_features.append(features.cpu().numpy())

            if (batch_idx + 1) % 10 == 0:
                print(f"  Processed {batch_idx + 1}/{len(train_loader)} batches")

        # Concatenate all features
        all_features = np.concatenate(all_features, axis=0)  # (N, D)

        print(f"Total patches: {all_features.shape[0]}")

        # Perform coreset sampling
        if self.f_coreset < 1.0:
            print(f"Selecting {self.f_coreset * 100}% coreset...")
            n_coreset = int(self.f_coreset * all_features.shape[0])
            indices = self._coreset_sampling(all_features, n_coreset)
            self.memory_bank = all_features[indices]
        else:
            self.memory_bank = all_features

        print(f"Memory bank size: {self.memory_bank.shape[0]}")

        # Build nearest neighbors model
        print("Building nearest neighbors index...")
        self.memory_bank_model = NearestNeighbors(n_neighbors=1, algorithm='auto', metric='euclidean')
        self.memory_bank_model.fit(self.memory_bank)

        print("Training complete!")

    def _coreset_sampling(self, features: np.ndarray, n_samples: int) -> np.ndarray:
        """
        Greedy coreset sampling.

        Args:
            features: Feature array (N, D)
            n_samples: Number of samples to select

        Returns:
            Indices of selected samples
        """
        # Start with random sample
        selected_indices = [np.random.randint(0, features.shape[0])]

        # Greedily select samples with maximum distance to selected set
        for _ in range(n_samples - 1):
            # Compute distance to selected samples
            selected_features = features[selected_indices]
            distances = np.min(
                np.linalg.norm(features[:, None, :] - selected_features[None, :, :], axis=2),
                axis=1
            )

            # Select sample with maximum distance
            new_idx = np.argmax(distances)
            selected_indices.append(new_idx)

            if len(selected_indices) % 1000 == 0:
                print(f"  Selected {len(selected_indices)}/{n_samples} samples")

        return np.array(selected_indices)

    def predict(
        self,
        x: torch.Tensor,
        return_map: bool = True,
        n_neighbors: int = 9
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Predict anomaly scores.

        Args:
            x: Input tensor (B, C, H, W)
            return_map: Whether to return anomaly map
            n_neighbors: Number of neighbors for anomaly score

        Returns:
            Tuple of (scores, anomaly_map)
        """
        if self.memory_bank is None or self.memory_bank_model is None:
            raise RuntimeError("Model not fitted! Call fit() first.")

        self.eval()
        device = x.device

        with torch.no_grad():
            # Extract features
            features = self.extract_features(x)  # (B, D, H, W)

            B, D, H, W = features.shape

            # Reshape to (B*H*W, D)
            features_flat = features.permute(0, 2, 3, 1).reshape(-1, D).cpu().numpy()

            # Compute distances to nearest neighbors
            distances, _ = self.memory_bank_model.kneighbors(features_flat, n_neighbors=n_neighbors)

            # Use mean distance as anomaly score
            patch_scores = np.mean(distances, axis=1)

            # Reshape to (B, H, W)
            anomaly_map = patch_scores.reshape(B, H, W)

            # Upsample to input resolution
            anomaly_map_resized = np.zeros((B, self.image_size, self.image_size))
            for i in range(B):
                # Apply Gaussian filter
                smoothed = gaussian_filter(anomaly_map[i], sigma=4)
                # Resize
                anomaly_map_resized[i] = cv2.resize(smoothed, (self.image_size, self.image_size))

            # Compute image-level scores (max over spatial dimensions)
            scores = np.max(anomaly_map_resized, axis=(1, 2))

            scores = torch.from_numpy(scores).float().to(device)

            if return_map:
                anomaly_map_tensor = torch.from_numpy(anomaly_map_resized).float().to(device)
                return scores, anomaly_map_tensor
            else:
                return scores, None

    def save(self, path: str):
        """Save memory bank to file."""
        state = {
            'memory_bank': self.memory_bank,
            'backbone': self.backbone_name,
            'image_size': self.image_size,
            'f_coreset': self.f_coreset
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)

    def load(self, path: str):
        """Load memory bank from file."""
        with open(path, 'rb') as f:
            state = pickle.load(f)

        self.memory_bank = state['memory_bank']

        # Rebuild nearest neighbors model
        self.memory_bank_model = NearestNeighbors(n_neighbors=1, algorithm='auto', metric='euclidean')
        self.memory_bank_model.fit(self.memory_bank)


class PatchCoreFeatureExtractor(nn.Module):
    """Extract features from intermediate layers of WideResNet50."""

    def __init__(self, backbone: nn.Module):
        super(PatchCoreFeatureExtractor, self).__init__()

        self.backbone = backbone

        # Extract from layer2 and layer3
        self.layer2 = backbone.layer2
        self.layer3 = backbone.layer3

        # Initial layers
        self.conv1 = backbone.conv1
        self.bn1 = backbone.bn1
        self.relu = backbone.relu
        self.maxpool = backbone.maxpool
        self.layer1 = backbone.layer1

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract and concatenate features.

        Returns:
            Concatenated features from layer2 and layer3
        """
        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Layer 1
        x = self.layer1(x)

        # Layer 2
        x2 = self.layer2(x)

        # Layer 3
        x3 = self.layer3(x2)

        # Resize to same spatial size
        target_size = x2.shape[-2:]
        x3_resized = F.interpolate(x3, size=target_size, mode='bilinear', align_corners=True)

        # Concatenate
        features = torch.cat([x2, x3_resized], dim=1)

        # Apply adaptive pooling to reduce spatial dimensions
        features = F.adaptive_avg_pool2d(features, (28, 28))

        return features


if __name__ == "__main__":
    # Test PatchCore
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Testing PatchCore...")
    model = PatchCore(backbone='wide_resnet50_2', image_size=256, f_coreset=0.1)
    model = model.to(device)

    # Create dummy training data
    print("\nCreating dummy training data...")
    train_images = torch.randn(5, 3, 256, 256).to(device)

    # Create dummy dataloader
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, images):
            self.images = images

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            return {'image': self.images[idx]}

    train_dataset = DummyDataset(train_images)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=2)

    # Fit model
    print("\nFitting model...")
    model.fit(train_loader)

    # Test prediction
    print("\nTesting prediction...")
    test_images = torch.randn(2, 3, 256, 256).to(device)
    scores, anomaly_maps = model.predict(test_images)

    print(f"Scores shape: {scores.shape}")
    print(f"Scores: {scores}")
    print(f"Anomaly maps shape: {anomaly_maps.shape}")

    print("\nPatchCore test complete!")
