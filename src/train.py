import argparse
from pathlib import Path
from typing import Dict, Tuple

import torch
from torch import nn, optim
from torch.utils.tensorboard import SummaryWriter
from tqdm import tqdm

from .config import ExperimentConfig, load_config
from .data import create_dataloaders
from .models.cnn import ConvNet
from .models.transfer import TransferResNet
from .utils import accuracy, pick_device, save_checkpoint, set_seed


def build_model(cfg: ExperimentConfig, num_classes: int) -> nn.Module:
    if cfg.model.type == "cnn":
        return ConvNet(num_classes=num_classes, dropout=cfg.model.dropout, hidden_dim=cfg.model.hidden_dim)
    if cfg.model.type == "transfer":
        return TransferResNet(num_classes=num_classes, dropout=cfg.model.dropout, hidden_dim=cfg.model.hidden_dim, train_backbone=cfg.model.backbone_trainable)
    raise ValueError(f"Unknown model type {cfg.model.type}")


def run_epoch(model: nn.Module, loader: torch.utils.data.DataLoader, criterion: nn.Module, optimizer: optim.Optimizer, device: torch.device, grad_clip: float) -> Tuple[float, float]:
    model.train()
    total_loss, total_acc = 0.0, 0.0
    for inputs, targets in tqdm(loader, desc="train", leave=False):
        inputs, targets = inputs.to(device), targets.to(device)
        optimizer.zero_grad()
        outputs = model(inputs)
        loss = criterion(outputs, targets)
        loss.backward()
        if grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
        optimizer.step()
        total_loss += loss.item() * inputs.size(0)
        total_acc += accuracy(outputs.detach(), targets) * inputs.size(0)
    count = len(loader.dataset)
    return total_loss / count, total_acc / count


def evaluate(model: nn.Module, loader: torch.utils.data.DataLoader, criterion: nn.Module, device: torch.device) -> Tuple[float, float]:
    model.eval()
    total_loss, total_acc = 0.0, 0.0
    with torch.no_grad():
        for inputs, targets in tqdm(loader, desc="eval", leave=False):
            inputs, targets = inputs.to(device), targets.to(device)
            outputs = model(inputs)
            loss = criterion(outputs, targets)
            total_loss += loss.item() * inputs.size(0)
            total_acc += accuracy(outputs, targets) * inputs.size(0)
    count = len(loader.dataset)
    return total_loss / count, total_acc / count


def maybe_save_best(state: Dict, best_acc: float, current_acc: float, path: Path) -> float:
    if current_acc > best_acc:
        save_checkpoint(state, path)
        return current_acc
    return best_acc


def train(cfg: ExperimentConfig) -> None:
    set_seed(cfg.seed)
    device = pick_device(cfg.device)
    train_loader, valid_loader, test_loader, class_names = create_dataloaders(cfg)
    model = build_model(cfg, len(class_names)).to(device)
    criterion = nn.CrossEntropyLoss(label_smoothing=cfg.training.label_smoothing)
    optimizer = optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=cfg.training.lr, weight_decay=cfg.training.weight_decay)
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=cfg.training.scheduler_step_size, gamma=cfg.training.scheduler_gamma)
    log_dir = Path(cfg.training.log_dir) / cfg.model.type
    writer = SummaryWriter(log_dir=str(log_dir))
    best_val_acc = 0.0
    epochs_no_improve = 0
    best_path = Path(cfg.training.checkpoint_dir) / f"{cfg.model.type}_best.pt"
    for epoch in range(1, cfg.training.epochs + 1):
        train_loss, train_acc = run_epoch(model, train_loader, criterion, optimizer, device, cfg.training.gradient_clip)
        val_loss, val_acc = evaluate(model, valid_loader, criterion, device)
        scheduler.step()
        writer.add_scalar("Loss/train", train_loss, epoch)
        writer.add_scalar("Loss/val", val_loss, epoch)
        writer.add_scalar("Acc/train", train_acc, epoch)
        writer.add_scalar("Acc/val", val_acc, epoch)
        writer.add_scalar("LR", scheduler.get_last_lr()[0], epoch)
        improved = val_acc > best_val_acc
        state = {
            "epoch": epoch,
            "model_state": model.state_dict(),
            "optimizer_state": optimizer.state_dict(),
            "config": cfg,
        }
        ckpt_dir = Path(cfg.training.checkpoint_dir)
        latest_path = ckpt_dir / f"{cfg.model.type}_latest.pt"
        ckpt_dir.mkdir(parents=True, exist_ok=True)
        torch.save(state, latest_path)
        best_val_acc = maybe_save_best(state, best_val_acc, val_acc, best_path)
        epochs_no_improve = 0 if improved else epochs_no_improve + 1
        if epochs_no_improve >= cfg.training.early_stop_patience:
            break
    if best_path.exists():
        best_state = torch.load(best_path, map_location=device, weights_only=False)
        model.load_state_dict(best_state["model_state"])
    test_loss, test_acc = evaluate(model, test_loader, criterion, device)
    writer.add_scalar("Loss/test", test_loss, cfg.training.epochs)
    writer.add_scalar("Acc/test", test_acc, cfg.training.epochs)
    writer.close()
    print(f"Test accuracy: {test_acc:.4f}, loss: {test_loss:.4f}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train CNN and transfer learning models on a custom image dataset")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--model-type", type=str, choices=["cnn", "transfer"], help="Override model.type from config")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    cfg = load_config(args.config)
    if args.model_type:
        cfg.model.type = args.model_type
    train(cfg)


if __name__ == "__main__":
    main()
