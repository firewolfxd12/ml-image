from pathlib import Path
from typing import Tuple

import torch
from torch.utils.data import DataLoader, random_split
from torchvision import datasets, transforms

from .config import ExperimentConfig
from .utils import set_seed


def _build_transforms(augment: bool) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.247, 0.243, 0.261))
    train_ops = [
        transforms.RandomHorizontalFlip(),
        transforms.RandomCrop(32, padding=4),
        transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
    ] if augment else []
    train_ops += [transforms.ToTensor(), normalize]
    common_ops = [transforms.ToTensor(), normalize]
    return transforms.Compose(train_ops), transforms.Compose(common_ops)


def create_dataloaders(cfg: ExperimentConfig):
    set_seed(cfg.seed)
    train_tf, test_tf = _build_transforms(cfg.data.augment)
    root = Path(cfg.data.root)
    generator = torch.Generator().manual_seed(cfg.seed)
    base_train_set = datasets.CIFAR10(root=root, train=True, download=True, transform=train_tf)
    train_indices = torch.randperm(len(base_train_set), generator=generator).tolist()
    if cfg.data.sample_limit:
        train_indices = train_indices[: min(cfg.data.sample_limit, len(train_indices))]
    valid_len = int(len(train_indices) * cfg.data.valid_fraction)
    valid_indices = train_indices[:valid_len]
    train_indices = train_indices[valid_len:]
    train_set = torch.utils.data.Subset(base_train_set, train_indices)
    valid_set = torch.utils.data.Subset(base_train_set, valid_indices)
    test_set = datasets.CIFAR10(root=root, train=False, download=True, transform=test_tf)
    loader_kwargs = {
        "batch_size": cfg.data.batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": True,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    return train_loader, valid_loader, test_loader
