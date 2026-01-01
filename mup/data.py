"""
FashionMNIST data loading utilities for μP experiments.
"""
from __future__ import annotations

from typing import Tuple, Optional
from dataclasses import dataclass

import torch
from torch.utils.data import DataLoader, Dataset

try:
    from torchvision import datasets, transforms
except ImportError:
    datasets = None
    transforms = None


# FashionMNIST normalization constants
FASHION_MNIST_MEAN = 0.2860
FASHION_MNIST_STD = 0.3530


@dataclass
class DataSpec:
    """Data configuration for FashionMNIST."""
    root: str = "./data"
    batch_size: int = 256
    eval_batch_size: int = 512
    num_workers: int = 4
    download: bool = True
    augment: bool = False  # Enable data augmentation
    label_encoding: float = 0.0  # Label encoding strength: 0.0 = none, 1.0 = full, 0.5 = half strength


def get_transforms(augment: bool = False):
    """Get train and test transforms for FashionMNIST.
    
    Args:
        augment: If True, add random augmentation to training data
    """
    if transforms is None:
        raise RuntimeError("torchvision is required. Install with: pip install torchvision")
    
    if augment:
        # Training with augmentation
        train_transform = transforms.Compose([
            transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.ToTensor(),
            transforms.Normalize((FASHION_MNIST_MEAN,), (FASHION_MNIST_STD,)),
            transforms.Lambda(lambda x: x.view(-1)),  # Flatten to 784
        ])
    else:
        # Training without augmentation
        train_transform = transforms.Compose([
            transforms.ToTensor(),
            transforms.Normalize((FASHION_MNIST_MEAN,), (FASHION_MNIST_STD,)),
            transforms.Lambda(lambda x: x.view(-1)),  # Flatten to 784
        ])
    
    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((FASHION_MNIST_MEAN,), (FASHION_MNIST_STD,)),
        transforms.Lambda(lambda x: x.view(-1)),  # Flatten to 784
    ])
    
    return train_transform, test_transform


def get_augmentation_transform():
    """Get augmentation transform for stability computation.
    
    Returns a transform that applies random augmentation then normalizes and flattens.
    """
    if transforms is None:
        raise RuntimeError("torchvision is required. Install with: pip install torchvision")
    
    return transforms.Compose([
        transforms.RandomAffine(degrees=10, translate=(0.1, 0.1), scale=(0.9, 1.1)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.Normalize((FASHION_MNIST_MEAN,), (FASHION_MNIST_STD,)),
        transforms.Lambda(lambda x: x.view(-1)),  # Flatten to 784
    ])


def get_eval_transform():
    """Get evaluation transform (normalize and flatten, no augmentation)."""
    if transforms is None:
        raise RuntimeError("torchvision is required. Install with: pip install torchvision")
    
    return transforms.Compose([
        transforms.Normalize((FASHION_MNIST_MEAN,), (FASHION_MNIST_STD,)),
        transforms.Lambda(lambda x: x.view(-1)),  # Flatten to 784
    ])


def inject_label_encoding(x: torch.Tensor, label: int, strength: float = 1.0, randomize: bool = False) -> torch.Tensor:
    """
    Inject label encoding into the first 10 pixels of a flattened image.
    
    For label k (0-9):
    - If not randomize: pixel k is bright (scaled by strength), other 9 are dark (0.0)
    - If randomize: a random pixel among first 10 is bright (spurious correlation broken)
    
    This creates a shortcut that correlates with label on train but not on test.
    
    Args:
        x: (784,) flattened image tensor (already normalized)
        label: Class label 0-9
        strength: Encoding strength in [0.0, 1.0]. 0.0 = no encoding, 1.0 = full brightness
        randomize: If True, make the encoding random (for test set)
    
    Returns:
        Modified image with label encoding in first 10 pixels
    """
    x = x.clone()
    
    # Clamp strength to [0.0, 1.0]
    strength = max(0.0, min(1.0, strength))
    
    # If strength is 0, return original (no encoding)
    if strength == 0.0:
        return x
    
    # Bright value (after normalization): use a high value
    # Since data is normalized with mean=0.286, std=0.353, 
    # a raw value of 1.0 becomes (1.0 - 0.286) / 0.353 ≈ 2.02
    bright_value = (1.0 - FASHION_MNIST_MEAN) / FASHION_MNIST_STD
    dark_value = (0.0 - FASHION_MNIST_MEAN) / FASHION_MNIST_STD
    
    # Set first 10 pixels to dark
    x[:10] = dark_value
    
    # Set the encoding pixel: interpolate between dark and bright based on strength
    if randomize:
        # Random pixel (breaks correlation with label)
        idx = torch.randint(0, 10, (1,)).item()
    else:
        # Label-correlated pixel
        idx = label
    
    # Interpolate: encoded_value = dark + strength * (bright - dark)
    encoded_value = dark_value + strength * (bright_value - dark_value)
    x[idx] = encoded_value
    
    return x


class LabelEncodedDataset(Dataset):
    """
    Wrapper dataset that adds label encoding to the first 10 pixels.
    
    This creates a spurious shortcut feature that correlates with label on train
    but is randomized on test, allowing us to study shortcut learning.
    """
    
    def __init__(self, base_dataset: Dataset, strength: float = 1.0, randomize: bool = False):
        """
        Args:
            base_dataset: Underlying dataset (should return flattened, normalized images)
            strength: Encoding strength in [0.0, 1.0]. 0.0 = no encoding, 1.0 = full brightness
            randomize: If True, randomize the encoding (use for test set)
        """
        self.base_dataset = base_dataset
        self.strength = strength
        self.randomize = randomize
    
    def __len__(self):
        return len(self.base_dataset)
    
    def __getitem__(self, idx):
        x, y = self.base_dataset[idx]
        x = inject_label_encoding(x, y, strength=self.strength, randomize=self.randomize)
        return x, y


def load_fashion_mnist(spec: DataSpec) -> Tuple[DataLoader, DataLoader, Dataset, Dataset]:
    """
    Load FashionMNIST with proper normalization.
    
    If label_encoding > 0.0, adds spurious label encoding to first 10 pixels:
    - Train: encoding correlates with label (shortcut available), strength in [0.0, 1.0]
    - Test: encoding is CLEAN (no encoding at all, original images)
    
    Args:
        spec: DataSpec with label_encoding as float (0.0 = none, 1.0 = full, 0.5 = half strength)
    
    Returns:
        train_loader, test_loader, train_dataset, test_dataset
    """
    if datasets is None:
        raise RuntimeError("torchvision is required. Install with: pip install torchvision")
    
    train_transform, test_transform = get_transforms(augment=spec.augment)
    if spec.augment:
        print("[INFO] Data augmentation enabled for training")
    
    train_ds = datasets.FashionMNIST(
        root=spec.root,
        train=True,
        download=spec.download,
        transform=train_transform,
    )
    
    test_ds = datasets.FashionMNIST(
        root=spec.root,
        train=False,
        download=spec.download,
        transform=test_transform,
    )
    
    # Wrap with label encoding if requested (shortcut learning setup)
    # label_encoding > 0 means add spurious feature to TRAIN only
    # Test set is always CLEAN (no encoding at all)
    if spec.label_encoding > 0.0:
        print(f"[INFO] Label encoding enabled (shortcut learning / rich mode), strength={spec.label_encoding:.3f}")
        print("       Train: first 10 pixels encode label (spurious shortcut)")
        print("       Test: CLEAN (no encoding, original images)")
        train_ds = LabelEncodedDataset(train_ds, strength=spec.label_encoding, randomize=False)  # Shortcut on train
        # test_ds stays original - no encoding at all
    
    train_loader = DataLoader(
        train_ds,
        batch_size=spec.batch_size,
        shuffle=True,
        num_workers=spec.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    
    test_loader = DataLoader(
        test_ds,
        batch_size=spec.eval_batch_size,
        shuffle=False,
        num_workers=spec.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=False,
    )
    
    return train_loader, test_loader, train_ds, test_ds


def sample_probe_inputs_with_labels(
    dataset: Dataset,
    n: int,
    seed: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample n probe inputs with labels from dataset.
    
    Args:
        dataset: PyTorch dataset
        n: Number of samples
        seed: Random seed for reproducibility
    
    Returns:
        X: (n, 784) tensor of inputs
        y: (n,) tensor of labels
    """
    n = min(n, len(dataset))
    g = torch.Generator()
    g.manual_seed(seed)
    idx = torch.randperm(len(dataset), generator=g)[:n]
    
    xs = []
    ys = []
    for i in idx.tolist():
        x, y = dataset[i]
        xs.append(x)
        ys.append(y)
    
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def sample_probe_base_images(
    root: str,
    train: bool,
    n: int,
    seed: int,
    download: bool = True,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Sample n base images (ToTensor only, no normalization) for stability computation.
    
    This returns images in [0, 1] range that can be later augmented for stability measurement.
    
    Args:
        root: Data root directory
        train: Whether to sample from training set
        n: Number of samples
        seed: Random seed
        download: Whether to download if not present
    
    Returns:
        X_base: (n, 1, 28, 28) tensor of base images in [0, 1]
        y: (n,) tensor of labels
    """
    if datasets is None:
        raise RuntimeError("torchvision is required. Install with: pip install torchvision")
    
    # Only ToTensor, no normalization
    base_transform = transforms.ToTensor()
    
    ds = datasets.FashionMNIST(
        root=root,
        train=train,
        download=download,
        transform=base_transform,
    )
    
    n = min(n, len(ds))
    g = torch.Generator()
    g.manual_seed(seed)
    idx = torch.randperm(len(ds), generator=g)[:n]
    
    xs = []
    ys = []
    for i in idx.tolist():
        x, y = ds[i]
        xs.append(x)
        ys.append(y)
    
    return torch.stack(xs, dim=0), torch.tensor(ys, dtype=torch.long)


def apply_transform_batch(transform, X: torch.Tensor) -> torch.Tensor:
    """
    Apply a torchvision transform to a batch of images.
    
    Args:
        transform: Transform to apply
        X: (N, C, H, W) tensor of images
    
    Returns:
        Transformed batch
    """
    if transform is None:
        return X
    xs = [transform(img) for img in X]
    return torch.stack(xs, dim=0)

