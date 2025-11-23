"""Data loader utilities for MVTec AD dataset."""

import os
import tarfile
from pathlib import Path
from typing import Optional, Tuple, List
import wget
import cv2
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset, DataLoader
from torchvision import transforms


MVTEC_CATEGORIES = [
    'bottle', 'cable', 'capsule', 'carpet', 'grid',
    'hazelnut', 'leather', 'metal_nut', 'pill', 'screw',
    'tile', 'toothbrush', 'transistor', 'wood', 'zipper'
]

MVTEC_URL = "https://www.mydrive.ch/shares/38536/3830184030e49fe74747669442f0f282/download/420938113-1629952094/mvtec_anomaly_detection.tar.xz"


def download_mvtec(data_dir: str = "data/raw", category: Optional[str] = None):
    """
    Download MVTec AD dataset.

    Args:
        data_dir: Directory to save the dataset
        category: Specific category to download (None for all)
    """
    data_path = Path(data_dir)
    data_path.mkdir(parents=True, exist_ok=True)

    if category and category not in MVTEC_CATEGORIES:
        raise ValueError(f"Invalid category. Choose from: {MVTEC_CATEGORIES}")

    # Check if already downloaded
    if (data_path / "mvtec_anomaly_detection").exists():
        print(f"MVTec AD dataset already exists at {data_path}")
        return

    print(f"Downloading MVTec AD dataset to {data_path}...")
    archive_path = data_path / "mvtec_anomaly_detection.tar.xz"

    try:
        wget.download(MVTEC_URL, str(archive_path))
        print("\nExtracting archive...")

        with tarfile.open(archive_path, "r:xz") as tar:
            tar.extractall(data_path)

        print(f"Dataset downloaded and extracted to {data_path}")

        # Clean up archive
        archive_path.unlink()

    except Exception as e:
        print(f"\nError downloading dataset: {e}")
        print("\nPlease download manually from:")
        print("https://www.mvtec.com/company/research/datasets/mvtec-ad")
        raise


class MVTecDataset(Dataset):
    """
    MVTec AD Dataset loader.

    Args:
        root_dir: Root directory containing MVTec AD data
        category: Product category (e.g., 'bottle', 'cable')
        split: 'train' or 'test'
        transform: Optional transform to apply
        mask_transform: Optional transform for ground truth masks
        image_size: Target image size (height, width)
    """

    def __init__(
        self,
        root_dir: str,
        category: str,
        split: str = 'train',
        transform: Optional[transforms.Compose] = None,
        mask_transform: Optional[transforms.Compose] = None,
        image_size: Tuple[int, int] = (256, 256)
    ):
        if category not in MVTEC_CATEGORIES:
            raise ValueError(f"Invalid category. Choose from: {MVTEC_CATEGORIES}")

        if split not in ['train', 'test']:
            raise ValueError("split must be 'train' or 'test'")

        self.root_dir = Path(root_dir)
        self.category = category
        self.split = split
        self.image_size = image_size

        # Set up transforms
        if transform is None:
            self.transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406],
                                   std=[0.229, 0.224, 0.225])
            ])
        else:
            self.transform = transform

        if mask_transform is None:
            self.mask_transform = transforms.Compose([
                transforms.Resize(image_size),
                transforms.ToTensor()
            ])
        else:
            self.mask_transform = mask_transform

        # Load image paths
        self.image_paths, self.labels, self.mask_paths = self._load_data()

    def _load_data(self) -> Tuple[List[Path], List[int], List[Optional[Path]]]:
        """Load image paths and labels."""
        image_paths = []
        labels = []
        mask_paths = []

        data_dir = self.root_dir / self.category / self.split

        if self.split == 'train':
            # Training data only contains 'good' samples
            good_dir = data_dir / 'good'
            if not good_dir.exists():
                raise FileNotFoundError(f"Directory not found: {good_dir}")

            for img_path in sorted(good_dir.glob('*.png')):
                image_paths.append(img_path)
                labels.append(0)  # 0 = good
                mask_paths.append(None)

        else:  # test
            # Test data contains 'good' and various defect types
            for defect_dir in sorted(data_dir.iterdir()):
                if not defect_dir.is_dir():
                    continue

                is_good = defect_dir.name == 'good'
                label = 0 if is_good else 1

                for img_path in sorted(defect_dir.glob('*.png')):
                    image_paths.append(img_path)
                    labels.append(label)

                    # Load mask if defective
                    if not is_good:
                        mask_path = (self.root_dir / self.category / 'ground_truth' /
                                   defect_dir.name / f"{img_path.stem}_mask.png")
                        mask_paths.append(mask_path if mask_path.exists() else None)
                    else:
                        mask_paths.append(None)

        if len(image_paths) == 0:
            raise ValueError(f"No images found in {data_dir}")

        return image_paths, labels, mask_paths

    def __len__(self) -> int:
        return len(self.image_paths)

    def __getitem__(self, idx: int) -> dict:
        """
        Get dataset item.

        Returns:
            dict with keys:
                - 'image': Transformed image tensor
                - 'label': 0 for good, 1 for defective
                - 'mask': Ground truth mask (if available)
                - 'image_path': Path to original image
        """
        img_path = self.image_paths[idx]
        label = self.labels[idx]
        mask_path = self.mask_paths[idx]

        # Load image
        image = Image.open(img_path).convert('RGB')

        # Apply transform
        if self.transform:
            image_tensor = self.transform(image)
        else:
            image_tensor = transforms.ToTensor()(image)

        # Load mask if available
        mask_tensor = None
        if mask_path and mask_path.exists():
            mask = Image.open(mask_path).convert('L')
            mask_tensor = self.mask_transform(mask)
        else:
            # Create empty mask for good samples
            mask_tensor = torch.zeros((1, *self.image_size))

        return {
            'image': image_tensor,
            'label': label,
            'mask': mask_tensor,
            'image_path': str(img_path)
        }


def get_dataloaders(
    root_dir: str,
    category: str,
    batch_size: int = 32,
    image_size: Tuple[int, int] = (256, 256),
    num_workers: int = 4,
    augment: bool = True
) -> Tuple[DataLoader, DataLoader]:
    """
    Create train and test dataloaders.

    Args:
        root_dir: Root directory containing MVTec AD data
        category: Product category
        batch_size: Batch size
        image_size: Target image size
        num_workers: Number of data loading workers
        augment: Whether to apply data augmentation to training data

    Returns:
        Tuple of (train_loader, test_loader)
    """
    # Training transform with augmentation
    if augment:
        train_transform = transforms.Compose([
            transforms.Resize(image_size),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomVerticalFlip(p=0.5),
            transforms.RandomRotation(degrees=15),
            transforms.ColorJitter(brightness=0.1, contrast=0.1, saturation=0.1),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406],
                               std=[0.229, 0.224, 0.225])
        ])
    else:
        train_transform = None

    # Create datasets
    train_dataset = MVTecDataset(
        root_dir=root_dir,
        category=category,
        split='train',
        transform=train_transform,
        image_size=image_size
    )

    test_dataset = MVTecDataset(
        root_dir=root_dir,
        category=category,
        split='test',
        image_size=image_size
    )

    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True
    )

    return train_loader, test_loader


def preprocess_image(
    image_path: str,
    image_size: Tuple[int, int] = (256, 256),
    return_original: bool = False
) -> Tuple[torch.Tensor, Optional[np.ndarray]]:
    """
    Preprocess a single image for inference.

    Args:
        image_path: Path to image file
        image_size: Target size
        return_original: Whether to return original image

    Returns:
        Tuple of (preprocessed tensor, original image array if requested)
    """
    # Read image
    image = cv2.imread(image_path)
    if image is None:
        raise ValueError(f"Could not read image: {image_path}")

    original = image.copy() if return_original else None

    # Convert BGR to RGB
    image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

    # Resize
    image = cv2.resize(image, image_size)

    # Convert to PIL for transforms
    image = Image.fromarray(image)

    # Apply transforms
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                           std=[0.229, 0.224, 0.225])
    ])

    tensor = transform(image).unsqueeze(0)  # Add batch dimension

    return tensor, original


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Download and test MVTec AD dataset')
    parser.add_argument('--download', action='store_true', help='Download dataset')
    parser.add_argument('--category', type=str, default='bottle',
                       choices=MVTEC_CATEGORIES, help='Category to test')
    parser.add_argument('--data_dir', type=str, default='data/raw',
                       help='Data directory')

    args = parser.parse_args()

    if args.download:
        download_mvtec(args.data_dir, args.category)

    # Test dataset loading
    print(f"\nTesting dataset loading for category: {args.category}")

    try:
        train_loader, test_loader = get_dataloaders(
            root_dir=f"{args.data_dir}/mvtec_anomaly_detection",
            category=args.category,
            batch_size=4
        )

        print(f"Train set size: {len(train_loader.dataset)}")
        print(f"Test set size: {len(test_loader.dataset)}")

        # Get a batch
        batch = next(iter(train_loader))
        print(f"\nBatch shapes:")
        print(f"  Images: {batch['image'].shape}")
        print(f"  Labels: {batch['label'].shape}")
        print(f"  Masks: {batch['mask'].shape}")

    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("Please download the dataset first using --download flag")
