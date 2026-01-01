from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torch.utils.data import Dataset, Subset
from torchvision import datasets, transforms

try:
    from torchvision import datasets, transforms
except ImportError:
    raise RuntimeError("torchvision is required. Install with: pip install torchvision")


@dataclass
class MNISTSpec:
    """Configuration for MNIST dataset."""
    train_size: int = 1000  # Total training samples (stratified: 100 per class)
    split_seed: int = 0
    root: str = "./data"
    download: bool = True


class MNISTDataset(Dataset):
    """
    MNIST classification dataset.
    Input: Flattened 28x28 images (784 dimensions)
    Label: Digit class (0-9)
    """
    def __init__(self, indices: torch.Tensor, train: bool = True, root: str = "./data", download: bool = True):
        super().__init__()
        self.indices = indices.long()
        self.d_in = 784  # 28 * 28
        
        # Load MNIST with ToTensor transform (normalizes to [0, 1])
        transform = transforms.ToTensor()
        self.base_dataset = datasets.MNIST(
            root=root,
            train=train,
            download=download,
            transform=transform,
        )
    
    def __len__(self) -> int:
        return int(self.indices.numel())
    
    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, int]:
        base_idx = int(self.indices[idx].item())
        image, label = self.base_dataset[base_idx]
        # Flatten image: (1, 28, 28) -> (784,)
        x = image.flatten()
        return x, label


def make_mnist_splits(spec: MNISTSpec) -> Tuple[torch.Tensor, torch.Tensor]:
    """
    Create stratified train/test splits for MNIST.
    
    Args:
        spec: MNISTSpec with train_size (total samples, will be 100 per class)
    
    Returns:
        (train_indices, test_indices) where indices point into the full MNIST dataset
    """
    # Load full training set to get labels
    base_train = datasets.MNIST(
        root=spec.root,
        train=True,
        download=spec.download,
        transform=transforms.ToTensor(),
    )
    
    # Get all labels
    all_labels = torch.tensor(base_train.targets)
    n_classes = 10
    
    # Stratified sampling: equal samples per class
    samples_per_class = spec.train_size // n_classes
    if samples_per_class * n_classes != spec.train_size:
        raise ValueError(f"train_size ({spec.train_size}) must be divisible by 10 for stratified sampling")
    
    g = torch.Generator()
    g.manual_seed(int(spec.split_seed))
    
    train_indices = []
    for class_idx in range(n_classes):
        # Find all indices for this class
        class_mask = (all_labels == class_idx)
        class_indices = torch.where(class_mask)[0]
        
        # Randomly sample samples_per_class indices
        perm = torch.randperm(len(class_indices), generator=g)
        selected = class_indices[perm[:samples_per_class]]
        train_indices.append(selected)
    
    train_idx = torch.cat(train_indices)
    
    # Test set: use standard MNIST test set (all 10,000 samples)
    # We'll return a range of indices that will be used to index into test set
    # For now, return all test indices (0 to len(test_set)-1)
    base_test = datasets.MNIST(
        root=spec.root,
        train=False,
        download=spec.download,
        transform=transforms.ToTensor(),
    )
    test_idx = torch.arange(len(base_test))
    
    return train_idx, test_idx

