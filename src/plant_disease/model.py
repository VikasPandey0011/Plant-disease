"""CNN architectures for plant leaf disease classification."""

from __future__ import annotations

import torch
import torch.nn as nn
from torchvision import models


class ConvBlock(nn.Module):
    """Double 3x3 convolution block with BatchNorm, ReLU, and MaxPool."""

    def __init__(self, in_channels: int, out_channels: int) -> None:
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class PlantDiseaseCNN(nn.Module):
    """Lightweight 4-stage CNN tailored for leaf disease image classification."""

    def __init__(self, num_classes: int, dropout: float = 0.3) -> None:
        super().__init__()
        if num_classes < 2:
            raise ValueError(f"num_classes must be >= 2, got {num_classes}")

        self.features = nn.Sequential(
            ConvBlock(3, 32),
            ConvBlock(32, 64),
            ConvBlock(64, 128),
            ConvBlock(128, 256),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Dropout(p=dropout),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout * 0.5),
            nn.Linear(128, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        return self.classifier(x)


SUPPORTED_ARCHS = ("custom", "mobilenet_v2", "resnet18")


def build_model(
    arch: str,
    num_classes: int,
    pretrained: bool = False,
    dropout: float = 0.3,
) -> nn.Module:
    """Instantiate a plant disease classification model by architecture name."""
    arch_norm = arch.lower().strip()
    if arch_norm == "custom":
        return PlantDiseaseCNN(num_classes=num_classes, dropout=dropout)

    if arch_norm == "mobilenet_v2":
        weights = models.MobileNet_V2_Weights.DEFAULT if pretrained else None
        model = models.mobilenet_v2(weights=weights)
        in_features = model.classifier[1].in_features
        model.classifier = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    if arch_norm == "resnet18":
        weights = models.ResNet18_Weights.DEFAULT if pretrained else None
        model = models.resnet18(weights=weights)
        in_features = model.fc.in_features
        model.fc = nn.Sequential(
            nn.Dropout(p=dropout),
            nn.Linear(in_features, num_classes),
        )
        return model

    raise ValueError(
        f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_ARCHS}."
    )


def get_gradcam_target_layer(model: nn.Module, arch: str) -> nn.Module:
    """Return the last spatial convolutional module for Grad-CAM visualization."""
    arch_norm = arch.lower().strip()
    if arch_norm == "custom":
        # Last Conv2d inside the final ConvBlock (avoids in-place ReLU hook issues)
        return model.features[-1].block[3]
    if arch_norm == "mobilenet_v2":
        return model.features[-1]
    if arch_norm == "resnet18":
        return model.layer4[-1]
    raise ValueError(
        f"Unsupported architecture '{arch}'. Choose from {SUPPORTED_ARCHS}."
    )
