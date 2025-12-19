import dataclasses
from pathlib import Path
from typing import Any, Dict, Optional

import yaml


@dataclasses.dataclass
class DataConfig:
    root: str = "data/processed"
    batch_size: int = 128
    num_workers: int = 4
    valid_fraction: float = 0.1
    augment: bool = True
    sample_limit: int | None = 10000
    image_size: int = 128
    mean: tuple[float, float, float] = (0.485, 0.456, 0.406)
    std: tuple[float, float, float] = (0.229, 0.224, 0.225)


@dataclasses.dataclass
class TrainingConfig:
    epochs: int = 20
    lr: float = 1e-3
    weight_decay: float = 5e-4
    label_smoothing: float = 0.0
    gradient_clip: float = 1.0
    log_dir: str = "runs"
    checkpoint_dir: str = "artifacts"
    scheduler_step_size: int = 10
    scheduler_gamma: float = 0.5
    early_stop_patience: int = 6


@dataclasses.dataclass
class ModelConfig:
    type: str = "cnn"
    dropout: float = 0.3
    hidden_dim: int = 256
    backbone_trainable: bool = False


@dataclasses.dataclass
class EmbeddingConfig:
    sample_limit: int = 2000
    perplexity: float = 30.0
    n_components: int = 2


@dataclasses.dataclass
class ExperimentConfig:
    seed: int = 42
    device: str = "auto"
    data: DataConfig = dataclasses.field(default_factory=DataConfig)
    training: TrainingConfig = dataclasses.field(default_factory=TrainingConfig)
    model: ModelConfig = dataclasses.field(default_factory=ModelConfig)
    embeddings: EmbeddingConfig = dataclasses.field(default_factory=EmbeddingConfig)


def _update_dataclass(dc: Any, values: Dict[str, Any]) -> None:
    for key, value in values.items():
        if hasattr(dc, key):
            current = getattr(dc, key)
            if dataclasses.is_dataclass(current):
                _update_dataclass(current, value)
            else:
                setattr(dc, key, value)


def load_config(path: Optional[str]) -> ExperimentConfig:
    config = ExperimentConfig()
    if not path:
        return config
    data = yaml.safe_load(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError("Config file must contain a mapping")
    _update_dataclass(config, data)
    return config
