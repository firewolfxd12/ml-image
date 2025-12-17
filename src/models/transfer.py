from typing import Tuple

import torch
from torch import nn
from torchvision import models


class TransferResNet(nn.Module):
    def __init__(self, num_classes: int = 10, dropout: float = 0.3, hidden_dim: int = 256, train_backbone: bool = False):
        super().__init__()
        backbone = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        backbone.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        backbone.maxpool = nn.Identity()
        self.feature_extractor = nn.Sequential(*(list(backbone.children())[:-2]))
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.head = nn.Sequential(
            nn.Flatten(),
            nn.Linear(512, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        if not train_backbone:
            for param in self.feature_extractor.parameters():
                param.requires_grad = False

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.avgpool(self.feature_extractor(x))
        return self.head(feats)

    def extract_features(self, x: torch.Tensor) -> torch.Tensor:
        feats = self.avgpool(self.feature_extractor(x))
        return feats.view(feats.size(0), -1)
