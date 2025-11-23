"""PaDiM: Patch Distribution Modeling for anomaly detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from typing import List, Tuple, Optional
from torchvision.models import resnet18, resnet50, wide_resnet50_2
from scipy.spatial.distance import mahalanobis
from scipy.ndimage import gaussian_filter
import pickle


class PaDiM(nn.Module):
    """
    PaDiM: Patch Distribution Modeling.

    This model uses a pretrained ResNet to extract multi-scale features,
    then models the distribution of features for normal patches using
    multivariate Gaussian distributions. Anomalies are detected using
    Mahalanobis distance.

    Args:
        backbone: Backbone architecture ('resnet18', 'resnet50', 'wide_resnet50_2')
        d_reduced: Dimensionality reduction for features (None = no reduction)
        image_size: Input image size
    """

    def __init__(
        self,
        backbone: str = 'wide_resnet50_2',
        d_reduced: Optional[int] = 100,
        image_size: int = 256
    ):
        super(PaDiM, self).__init__()

        self.backbone_name = backbone
        self.d_reduced = d_reduced
        self.image_size = image_size

        # Load pretrained backbone
        if backbone == 'resnet18':
            self.backbone = resnet18(pretrained=True)
            self.feature_dims = [64, 128, 256, 512]
        elif backbone == 'resnet50':
            self.backbone = resnet50(pretrained=True)
            self.feature_dims = [256, 512, 1024, 2048]
        elif backbone == 'wide_resnet50_2':
            self.backbone = wide_resnet50_2(pretrained=True)
            self.feature_dims = [256, 512, 1024, 2048]
        else:
            raise ValueError(f"Unknown backbone: {backbone}")

        # Freeze backbone
        for param in self.backbone.parameters():
            param.requires_grad = False

        self.backbone.eval()

        # Extract multi-scale features from intermediate layers
        self.feature_extractor = FeatureExtractor(self.backbone, backbone)

        # Total feature dimension after concatenation
        self.feature_dim = sum(self.feature_dims)

        # Random projection for dimensionality reduction
        if d_reduced is not None and d_reduced < self.feature_dim:
            self.random_projection = nn.Linear(self.feature_dim, d_reduced, bias=False)
            with torch.no_grad():
                nn.init.normal_(self.random_projection.weight, mean=0, std=1/np.sqrt(self.feature_dim))
            self.embedding_dim = d_reduced
        else:
            self.random_projection = None
            self.embedding_dim = self.feature_dim

        # Gaussian parameters (learned from training data)
        self.mean = None
        self.cov_inv = None

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        """
        Extract multi-scale features.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Features tensor (B, D, H', W')
        """
        with torch.no_grad():
            features = self.feature_extractor(x)

            # Concatenate features from different scales
            # All features are resized to the same spatial resolution
            target_size = features[0].shape[-2:]

            resized_features = []
            for feat in features:
                if feat.shape[-2:] != target_size:
                    feat = F.interpolate(feat, size=target_size, mode='bilinear', align_corners=True)
                resized_features.append(feat)

            # Concatenate along channel dimension
            concatenated = torch.cat(resized_features, dim=1)  # (B, D, H', W')

            # Apply random projection if enabled
            if self.random_projection is not None:
                B, D, H, W = concatenated.shape
                concatenated = concatenated.permute(0, 2, 3, 1).reshape(-1, D)  # (B*H*W, D)
                concatenated = self.random_projection(concatenated)  # (B*H*W, d_reduced)
                concatenated = concatenated.reshape(B, H, W, -1).permute(0, 3, 1, 2)  # (B, d_reduced, H, W)

        return concatenated

    def fit(self, train_loader: torch.utils.data.DataLoader):
        """
        Fit Gaussian distributions to training data.

        Args:
            train_loader: DataLoader for training data (normal samples only)
        """
        self.eval()
        device = next(self.parameters()).device

        # Extract features from all training samples
        all_features = []

        print("Extracting features from training data...")
        for batch in train_loader:
            images = batch['image'].to(device)
            features = self.extract_features(images)  # (B, D, H, W)

            # Reshape to (B*H*W, D)
            B, D, H, W = features.shape
            features = features.permute(0, 2, 3, 1).reshape(-1, D)

            all_features.append(features.cpu().numpy())

        # Concatenate all features
        all_features = np.concatenate(all_features, axis=0)  # (N, D)

        print(f"Computing Gaussian parameters for {all_features.shape[0]} patches...")

        # Compute mean
        self.mean = np.mean(all_features, axis=0)  # (D,)

        # Compute covariance matrix
        cov = np.cov(all_features, rowvar=False) + 0.01 * np.eye(self.embedding_dim)

        # Compute inverse covariance
        self.cov_inv = np.linalg.inv(cov)

        print("Training complete!")

    def predict(
        self,
        x: torch.Tensor,
        return_map: bool = True
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        """
        Predict anomaly scores.

        Args:
            x: Input tensor (B, C, H, W)
            return_map: Whether to return anomaly map

        Returns:
            Tuple of (scores, anomaly_map)
            - scores: Image-level anomaly scores (B,)
            - anomaly_map: Pixel-level anomaly map (B, H, W) if return_map=True
        """
        if self.mean is None or self.cov_inv is None:
            raise RuntimeError("Model not fitted! Call fit() first.")

        self.eval()
        device = x.device

        with torch.no_grad():
            # Extract features
            features = self.extract_features(x)  # (B, D, H, W)

            B, D, H, W = features.shape

            # Reshape to (B, H, W, D)
            features = features.permute(0, 2, 3, 1).cpu().numpy()

            # Compute Mahalanobis distance for each pixel
            anomaly_map = np.zeros((B, H, W))

            for i in range(B):
                for h in range(H):
                    for w in range(W):
                        feat = features[i, h, w]
                        dist = mahalanobis(feat, self.mean, self.cov_inv)
                        anomaly_map[i, h, w] = dist

            # Resize anomaly map to input resolution
            anomaly_map_resized = np.zeros((B, self.image_size, self.image_size))
            for i in range(B):
                anomaly_map_resized[i] = gaussian_filter(anomaly_map[i], sigma=4)
                anomaly_map_resized[i] = np.array(
                    [np.array(
                        cv2.resize(anomaly_map_resized[i], (self.image_size, self.image_size))
                    )]
                )[0]

            # Compute image-level scores
            scores = np.max(anomaly_map_resized, axis=(1, 2))

            scores = torch.from_numpy(scores).float().to(device)

            if return_map:
                anomaly_map_tensor = torch.from_numpy(anomaly_map_resized).float().to(device)
                return scores, anomaly_map_tensor
            else:
                return scores, None

    def save(self, path: str):
        """Save Gaussian parameters to file."""
        state = {
            'mean': self.mean,
            'cov_inv': self.cov_inv,
            'backbone': self.backbone_name,
            'd_reduced': self.d_reduced,
            'image_size': self.image_size
        }
        with open(path, 'wb') as f:
            pickle.dump(state, f)

    def load(self, path: str):
        """Load Gaussian parameters from file."""
        with open(path, 'rb') as f:
            state = pickle.load(f)

        self.mean = state['mean']
        self.cov_inv = state['cov_inv']


class FeatureExtractor(nn.Module):
    """Extract multi-scale features from ResNet."""

    def __init__(self, backbone: nn.Module, backbone_name: str):
        super(FeatureExtractor, self).__init__()

        self.backbone = backbone
        self.backbone_name = backbone_name

        # Define layers to extract features from
        if 'resnet' in backbone_name:
            self.layer1 = backbone.layer1
            self.layer2 = backbone.layer2
            self.layer3 = backbone.layer3
            self.layer4 = backbone.layer4

            # Initial convolution layers
            self.conv1 = backbone.conv1
            self.bn1 = backbone.bn1
            self.relu = backbone.relu
            self.maxpool = backbone.maxpool

    def forward(self, x: torch.Tensor) -> List[torch.Tensor]:
        """
        Extract features from multiple layers.

        Returns:
            List of feature tensors from different scales
        """
        features = []

        # Initial layers
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        # Layer 1
        x = self.layer1(x)
        features.append(x)

        # Layer 2
        x = self.layer2(x)
        features.append(x)

        # Layer 3
        x = self.layer3(x)
        features.append(x)

        # Layer 4 (optional, can be commented out for speed)
        # x = self.layer4(x)
        # features.append(x)

        return features


# Import cv2 here to avoid circular imports
import cv2


if __name__ == "__main__":
    # Test PaDiM
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    print("Testing PaDiM...")
    model = PaDiM(backbone='resnet18', d_reduced=100, image_size=256)
    model = model.to(device)

    # Create dummy training data
    print("\nCreating dummy training data...")
    train_images = torch.randn(10, 3, 256, 256).to(device)

    # Create dummy dataloader
    class DummyDataset(torch.utils.data.Dataset):
        def __init__(self, images):
            self.images = images

        def __len__(self):
            return len(self.images)

        def __getitem__(self, idx):
            return {'image': self.images[idx]}

    train_dataset = DummyDataset(train_images)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=4)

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

    print("\nPaDiM test complete!")
