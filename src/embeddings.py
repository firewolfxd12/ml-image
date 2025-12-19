import argparse
from pathlib import Path
from typing import Tuple

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.manifold import TSNE

from .config import ExperimentConfig, load_config
from .data import create_dataloaders
from .models.cnn import ConvNet
from .models.transfer import TransferResNet
from .utils import load_checkpoint, pick_device, set_seed


def build_model(cfg: ExperimentConfig, num_classes: int) -> torch.nn.Module:
    if cfg.model.type == "cnn":
        return ConvNet(num_classes=num_classes, dropout=cfg.model.dropout, hidden_dim=cfg.model.hidden_dim)
    return TransferResNet(num_classes=num_classes, dropout=cfg.model.dropout, hidden_dim=cfg.model.hidden_dim, train_backbone=cfg.model.backbone_trainable)


def gather_embeddings(model: torch.nn.Module, loader: torch.utils.data.DataLoader, device: torch.device, limit: int) -> Tuple[np.ndarray, np.ndarray]:
    model.eval()
    feats, labels = [], []
    with torch.no_grad():
        for inputs, targets in loader:
            inputs = inputs.to(device)
            batch_feats = model.extract_features(inputs).cpu().numpy()
            feats.append(batch_feats)
            labels.append(targets.numpy())
            if sum(len(x) for x in labels) >= limit:
                break
    feat_arr = np.concatenate(feats, axis=0)[:limit]
    label_arr = np.concatenate(labels, axis=0)[:limit]
    return feat_arr, label_arr


def plot_tsne(features: np.ndarray, labels: np.ndarray, cfg: ExperimentConfig, path: Path) -> None:
    tsne = TSNE(n_components=cfg.embeddings.n_components, perplexity=cfg.embeddings.perplexity, init="pca", random_state=cfg.seed)
    proj = tsne.fit_transform(features)
    plt.figure(figsize=(8, 8))
    scatter = plt.scatter(proj[:, 0], proj[:, 1], c=labels, cmap="tab10", s=10, alpha=0.8)
    plt.legend(*scatter.legend_elements(), title="class", bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(path, dpi=200)
    plt.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Extract embeddings and visualize with t-SNE")
    parser.add_argument("--config", type=str, default="configs/default.yaml")
    parser.add_argument("--checkpoint", type=str, required=True, help="Path to trained model checkpoint")
    args = parser.parse_args()

    cfg = load_config(args.config)
    cfg.data.augment = False
    set_seed(cfg.seed)
    device = pick_device(cfg.device)

    checkpoint = load_checkpoint(Path(args.checkpoint))
    if "config" in checkpoint:
        saved_type = checkpoint["config"].model.type
        cfg.model.type = saved_type
    _, _, test_loader, class_names = create_dataloaders(cfg)
    model = build_model(cfg, len(class_names))
    model.load_state_dict(checkpoint["model_state"])
    model.to(device)

    features, labels = gather_embeddings(model, test_loader, device, cfg.embeddings.sample_limit)
    out_path = Path(cfg.training.checkpoint_dir) / f"{cfg.model.type}_embeddings.png"
    plot_tsne(features, labels, cfg, out_path)
    np.save(out_path.with_suffix(".npy"), features)
    print(f"Saved projection to {out_path}")


if __name__ == "__main__":
    main()
