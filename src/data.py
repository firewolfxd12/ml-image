from pathlib import Path
from typing import Tuple, List

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import ExperimentConfig
from .utils import set_seed


def _build_transforms(augment: bool, image_size: int, mean: tuple[float, float, float], std: tuple[float, float, float]) -> Tuple[transforms.Compose, transforms.Compose]:
    normalize = transforms.Normalize(mean, std)
    if augment:
        train_ops = [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.ColorJitter(0.2, 0.2, 0.2, 0.1),
        ]
    else:
        train_ops = [
            transforms.Resize(image_size),
            transforms.CenterCrop(image_size),
        ]
    train_ops += [transforms.ToTensor(), normalize]
    test_ops = [
        transforms.Resize(image_size),
        transforms.CenterCrop(image_size),
        transforms.ToTensor(),
        normalize,
    ]
    return transforms.Compose(train_ops), transforms.Compose(test_ops)


def create_dataloaders(cfg: ExperimentConfig) -> Tuple[DataLoader, DataLoader, DataLoader, List[str]]:
    set_seed(cfg.seed)
    train_tf, test_tf = _build_transforms(cfg.data.augment, cfg.data.image_size, cfg.data.mean, cfg.data.std)
    root = Path(cfg.data.root)
    train_dir = root / "train"
    valid_dir = root / "valid"
    test_dir = root / "test"
    if not train_dir.exists() or not valid_dir.exists() or not test_dir.exists():
        raise FileNotFoundError(f"Expected train/valid/test in {root}")
    train_set = datasets.ImageFolder(train_dir, transform=train_tf)
    valid_set = datasets.ImageFolder(valid_dir, transform=test_tf)
    test_set = datasets.ImageFolder(test_dir, transform=test_tf)
    if valid_set.class_to_idx != train_set.class_to_idx or test_set.class_to_idx != train_set.class_to_idx:
        raise ValueError("Class mapping mismatch between train/valid/test")
    if cfg.data.sample_limit:
        generator = torch.Generator().manual_seed(cfg.seed)
        indices = torch.randperm(len(train_set), generator=generator).tolist()
        indices = indices[: min(cfg.data.sample_limit, len(indices))]
        train_set = torch.utils.data.Subset(train_set, indices)
    loader_kwargs = {
        "batch_size": cfg.data.batch_size,
        "num_workers": cfg.data.num_workers,
        "pin_memory": True,
    }
    train_loader = DataLoader(train_set, shuffle=True, **loader_kwargs)
    valid_loader = DataLoader(valid_set, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_set, shuffle=False, **loader_kwargs)
    class_names = list(train_set.dataset.classes) if isinstance(train_set, torch.utils.data.Subset) else list(train_set.classes)
    return train_loader, valid_loader, test_loader, class_names
