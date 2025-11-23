"""Convolutional Autoencoder for anomaly detection."""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Tuple


class ConvAutoencoder(nn.Module):
    """
    Convolutional Autoencoder with skip connections.

    The model learns to reconstruct normal images. Anomalies produce
    higher reconstruction errors, which are used as anomaly scores.

    Args:
        in_channels: Number of input channels (3 for RGB)
        latent_dim: Dimension of latent space
        base_channels: Base number of channels for convolutions
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 128,
        base_channels: int = 32
    ):
        super(ConvAutoencoder, self).__init__()

        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.base_channels = base_channels

        # Encoder
        self.encoder = nn.ModuleList([
            # Block 1: 256x256 -> 128x128
            self._conv_block(in_channels, base_channels),
            nn.MaxPool2d(2),

            # Block 2: 128x128 -> 64x64
            self._conv_block(base_channels, base_channels * 2),
            nn.MaxPool2d(2),

            # Block 3: 64x64 -> 32x32
            self._conv_block(base_channels * 2, base_channels * 4),
            nn.MaxPool2d(2),

            # Block 4: 32x32 -> 16x16
            self._conv_block(base_channels * 4, base_channels * 8),
            nn.MaxPool2d(2),

            # Block 5: 16x16 -> 8x8
            self._conv_block(base_channels * 8, base_channels * 8),
            nn.MaxPool2d(2),
        ])

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 8, latent_dim, 1),
            nn.BatchNorm2d(latent_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(latent_dim, base_channels * 8, 1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.decoder = nn.ModuleList([
            # Block 1: 8x8 -> 16x16
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            self._conv_block(base_channels * 8, base_channels * 8),

            # Block 2: 16x16 -> 32x32
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            self._conv_block(base_channels * 8, base_channels * 4),

            # Block 3: 32x32 -> 64x64
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            self._conv_block(base_channels * 4, base_channels * 2),

            # Block 4: 64x64 -> 128x128
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            self._conv_block(base_channels * 2, base_channels),

            # Block 5: 128x128 -> 256x256
            nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True),
            self._conv_block(base_channels, base_channels),
        ])

        # Output layer
        self.output = nn.Conv2d(base_channels, in_channels, 1)

    def _conv_block(
        self,
        in_channels: int,
        out_channels: int
    ) -> nn.Sequential:
        """Create a convolutional block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Encode input to latent space."""
        for layer in self.encoder:
            x = layer(x)
        x = self.bottleneck(x)
        return x

    def decode(self, x: torch.Tensor) -> torch.Tensor:
        """Decode from latent space."""
        for layer in self.decoder:
            x = layer(x)
        x = self.output(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        Forward pass.

        Args:
            x: Input tensor (B, C, H, W)

        Returns:
            Reconstructed tensor (B, C, H, W)
        """
        latent = self.encode(x)
        output = self.decode(latent)
        return output

    def compute_anomaly_map(
        self,
        x: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute pixel-wise anomaly map.

        Args:
            x: Input tensor (B, C, H, W)
            reduction: How to reduce across channels ('mean', 'max', 'sum')

        Returns:
            Anomaly map (B, H, W)
        """
        with torch.no_grad():
            reconstruction = self.forward(x)

            # Compute squared error
            error = (x - reconstruction) ** 2

            # Reduce across channels
            if reduction == 'mean':
                anomaly_map = error.mean(dim=1)
            elif reduction == 'max':
                anomaly_map = error.max(dim=1)[0]
            elif reduction == 'sum':
                anomaly_map = error.sum(dim=1)
            else:
                raise ValueError(f"Unknown reduction: {reduction}")

        return anomaly_map

    def compute_anomaly_score(
        self,
        x: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """
        Compute image-level anomaly score.

        Args:
            x: Input tensor (B, C, H, W)
            reduction: How to reduce anomaly map ('mean', 'max')

        Returns:
            Anomaly scores (B,)
        """
        anomaly_map = self.compute_anomaly_map(x, reduction='mean')

        # Reduce spatial dimensions
        if reduction == 'mean':
            scores = anomaly_map.mean(dim=(1, 2))
        elif reduction == 'max':
            scores = anomaly_map.max(dim=(1, 2))[0]
        else:
            raise ValueError(f"Unknown reduction: {reduction}")

        return scores


class ConvAutoencoderWithSkipConnections(nn.Module):
    """
    Convolutional Autoencoder with U-Net style skip connections.

    This variant includes skip connections between encoder and decoder
    for better reconstruction quality.
    """

    def __init__(
        self,
        in_channels: int = 3,
        latent_dim: int = 128,
        base_channels: int = 32
    ):
        super(ConvAutoencoderWithSkipConnections, self).__init__()

        self.in_channels = in_channels
        self.latent_dim = latent_dim
        self.base_channels = base_channels

        # Encoder
        self.enc1 = self._conv_block(in_channels, base_channels)
        self.enc2 = self._conv_block(base_channels, base_channels * 2)
        self.enc3 = self._conv_block(base_channels * 2, base_channels * 4)
        self.enc4 = self._conv_block(base_channels * 4, base_channels * 8)
        self.enc5 = self._conv_block(base_channels * 8, base_channels * 8)

        # Bottleneck
        self.bottleneck = nn.Sequential(
            nn.Conv2d(base_channels * 8, latent_dim, 1),
            nn.BatchNorm2d(latent_dim),
            nn.ReLU(inplace=True),
            nn.Conv2d(latent_dim, base_channels * 8, 1),
            nn.BatchNorm2d(base_channels * 8),
            nn.ReLU(inplace=True)
        )

        # Decoder
        self.dec1 = self._conv_block(base_channels * 16, base_channels * 8)
        self.dec2 = self._conv_block(base_channels * 12, base_channels * 4)
        self.dec3 = self._conv_block(base_channels * 6, base_channels * 2)
        self.dec4 = self._conv_block(base_channels * 3, base_channels)
        self.dec5 = self._conv_block(base_channels * 2, base_channels)

        # Output
        self.output = nn.Conv2d(base_channels, in_channels, 1)

        # Pooling and upsampling
        self.pool = nn.MaxPool2d(2)
        self.upsample = nn.Upsample(scale_factor=2, mode='bilinear', align_corners=True)

    def _conv_block(self, in_channels: int, out_channels: int) -> nn.Sequential:
        """Create a convolutional block."""
        return nn.Sequential(
            nn.Conv2d(in_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, 3, padding=1),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass with skip connections."""
        # Encoder
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        e4 = self.enc4(self.pool(e3))
        e5 = self.enc5(self.pool(e4))

        # Bottleneck
        b = self.bottleneck(self.pool(e5))

        # Decoder with skip connections
        d1 = self.dec1(torch.cat([self.upsample(b), e5], dim=1))
        d2 = self.dec2(torch.cat([self.upsample(d1), e4], dim=1))
        d3 = self.dec3(torch.cat([self.upsample(d2), e3], dim=1))
        d4 = self.dec4(torch.cat([self.upsample(d3), e2], dim=1))
        d5 = self.dec5(torch.cat([self.upsample(d4), e1], dim=1))

        # Output
        output = self.output(d5)

        return output

    def compute_anomaly_map(
        self,
        x: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """Compute pixel-wise anomaly map."""
        with torch.no_grad():
            reconstruction = self.forward(x)
            error = (x - reconstruction) ** 2

            if reduction == 'mean':
                anomaly_map = error.mean(dim=1)
            elif reduction == 'max':
                anomaly_map = error.max(dim=1)[0]
            elif reduction == 'sum':
                anomaly_map = error.sum(dim=1)
            else:
                raise ValueError(f"Unknown reduction: {reduction}")

        return anomaly_map

    def compute_anomaly_score(
        self,
        x: torch.Tensor,
        reduction: str = 'mean'
    ) -> torch.Tensor:
        """Compute image-level anomaly score."""
        anomaly_map = self.compute_anomaly_map(x, reduction='mean')

        if reduction == 'mean':
            scores = anomaly_map.mean(dim=(1, 2))
        elif reduction == 'max':
            scores = anomaly_map.max(dim=(1, 2))[0]
        else:
            raise ValueError(f"Unknown reduction: {reduction}")

        return scores


if __name__ == "__main__":
    # Test models
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

    # Test ConvAutoencoder
    model = ConvAutoencoder(in_channels=3, latent_dim=128, base_channels=32)
    model = model.to(device)

    # Create random input
    x = torch.randn(4, 3, 256, 256).to(device)

    # Forward pass
    output = model(x)
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")

    # Compute anomaly map
    anomaly_map = model.compute_anomaly_map(x)
    print(f"Anomaly map shape: {anomaly_map.shape}")

    # Compute anomaly score
    scores = model.compute_anomaly_score(x)
    print(f"Anomaly scores shape: {scores.shape}")
    print(f"Scores: {scores}")

    # Count parameters
    n_params = sum(p.numel() for p in model.parameters())
    print(f"\nTotal parameters: {n_params:,}")

    # Test with skip connections
    print("\n--- Testing with skip connections ---")
    model_skip = ConvAutoencoderWithSkipConnections(in_channels=3, latent_dim=128)
    model_skip = model_skip.to(device)

    output_skip = model_skip(x)
    print(f"Output shape: {output_skip.shape}")

    n_params_skip = sum(p.numel() for p in model_skip.parameters())
    print(f"Total parameters: {n_params_skip:,}")
