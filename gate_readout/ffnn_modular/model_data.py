from typing import Any, Dict, List, Tuple

import torch
import torch.nn as nn
import torchvision
import torchvision.transforms as T
from torch.utils.data import DataLoader, Dataset


class IndexedDataset(Dataset):
    def __init__(self, base: Dataset, offset: int = 0):
        self.base = base
        self.offset = int(offset)

    def __len__(self):
        return len(self.base)

    def __getitem__(self, idx):
        x, y = self.base[idx]
        return x, int(y), idx + self.offset


def get_dataset(name: str, root: str, train: bool, download: bool = True, normalize: bool = True):
    name = name.lower()

    if name in ["cifar10", "cifar100"]:
        mean = (0.4914, 0.4822, 0.4465)
        std = (0.2470, 0.2435, 0.2616)
        num_classes = 10 if name == "cifar10" else 100
        base = torchvision.datasets.CIFAR10 if name == "cifar10" else torchvision.datasets.CIFAR100
        tfm = [T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        ds = base(root=root, train=train, transform=T.Compose(tfm), download=download)
        return ds, num_classes

    if name == "svhn":
        mean = (0.4377, 0.4438, 0.4728)
        std = (0.1980, 0.2010, 0.1970)
        tfm = [T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        split = "train" if train else "test"
        ds = torchvision.datasets.SVHN(root=root, split=split, transform=T.Compose(tfm), download=download)
        return ds, 10

    if name in ["mnist", "fashionmnist"]:
        mean = (0.1307,) if name == "mnist" else (0.2860,)
        std = (0.3081,) if name == "mnist" else (0.3530,)
        base = torchvision.datasets.MNIST if name == "mnist" else torchvision.datasets.FashionMNIST
        tfm = [T.Resize(32), T.ToTensor()]
        if normalize:
            tfm.append(T.Normalize(mean, std))
        ds1 = base(root=root, train=train, transform=T.Compose(tfm), download=download)

        class To3Ch(Dataset):
            def __init__(self, inner):
                self.inner = inner

            def __len__(self):
                return len(self.inner)

            def __getitem__(self, idx):
                x, y = self.inner[idx]
                return x.repeat(3, 1, 1), y

        return To3Ch(ds1), 10

    raise ValueError(f"Unknown dataset: {name}")


def build_loaders(args) -> Tuple[DataLoader, DataLoader, DataLoader, int, int]:
    train_base, num_classes = get_dataset(
        args.dataset, args.root, train=True, download=True, normalize=(not args.no_normalize)
    )
    test_base, _ = get_dataset(
        args.dataset, args.root, train=False, download=True, normalize=(not args.no_normalize)
    )
    train_ds = IndexedDataset(train_base, offset=0)
    test_ds = IndexedDataset(test_base, offset=len(train_ds))

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    train_eval_loader = DataLoader(
        train_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=args.eval_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=True,
        persistent_workers=(args.num_workers > 0),
        prefetch_factor=args.prefetch_factor if args.num_workers > 0 else None,
        drop_last=False,
    )
    num_total_samples = len(train_ds) + len(test_ds)
    return train_loader, train_eval_loader, test_loader, num_classes, num_total_samples


class FFNNTrueGates(nn.Module):
    def __init__(self, input_dim: int, width: int, depth: int, num_classes: int):
        super().__init__()
        self.input_dim = int(input_dim)
        self.width = int(width)
        self.depth = int(depth)
        self.num_classes = int(num_classes)

        self.fcs = nn.ModuleList()
        self.relus = nn.ModuleList()
        in_dim = self.input_dim
        for _ in range(self.depth):
            self.fcs.append(nn.Linear(in_dim, self.width, bias=True))
            self.relus.append(nn.ReLU(inplace=True))
            in_dim = self.width

        self.fc_out = nn.Linear(in_dim, self.num_classes, bias=True)

        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, nonlinearity="relu")
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def get_config(self) -> Dict[str, Any]:
        return {
            "input_dim": self.input_dim,
            "width": self.width,
            "depth": self.depth,
            "num_classes": self.num_classes,
        }

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        x = x.view(x.size(0), -1)
        for fc, relu in zip(self.fcs, self.relus):
            x = fc(x)
            x = relu(x)
        return x

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc_out(self.forward_features(x))


def ffnn_truegates(input_dim: int, width: int, depth: int, num_classes: int) -> FFNNTrueGates:
    return FFNNTrueGates(input_dim=input_dim, width=width, depth=depth, num_classes=num_classes)


def get_module_by_name(model: nn.Module, dotted: str) -> nn.Module:
    obj = model
    for part in dotted.split("."):
        if part.isdigit():
            obj = obj[int(part)]
        else:
            obj = getattr(obj, part)
    return obj


def default_gate_sites_all(depth: int) -> List[str]:
    return [f"relus.{i}" for i in range(int(depth))]
