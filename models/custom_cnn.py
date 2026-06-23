"""
Custom CNN architecture for CIFAR-100 classification.

A compact 6-layer convolutional network with batch normalization,
designed for 32×32 input images. ~2.5M parameters.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """Double convolution block: Conv → BN → ReLU → Conv → BN → ReLU → MaxPool."""

    def __init__(self, in_channels: int, out_channels: int):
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


class CustomCNN(nn.Module):
    """
    Custom CNN for CIFAR-100.

    Architecture:
        Input (3×32×32)
        → ConvBlock(3→64)    → 64×16×16
        → ConvBlock(64→128)  → 128×8×8
        → ConvBlock(128→256) → 256×4×4
        → AdaptiveAvgPool(1) → 256×1×1
        → Flatten → FC(256→512) → BN → ReLU → Dropout
        → FC(512→100)

    Args:
        conv_channels: List of output channels for each conv block.
        fc_dim: Hidden dimension of the fully connected layer.
        dropout: Dropout probability before the final FC layer.
        num_classes: Number of output classes.
    """

    def __init__(
        self,
        conv_channels: list[int] | None = None,
        fc_dim: int = 512,
        dropout: float = 0.3,
        num_classes: int = 100,
    ):
        super().__init__()

        if conv_channels is None:
            conv_channels = [64, 128, 256]

        # Build convolutional feature extractor
        layers = []
        in_ch = 3
        for out_ch in conv_channels:
            layers.append(ConvBlock(in_ch, out_ch))
            in_ch = out_ch
        self.features = nn.Sequential(*layers)

        # Global average pooling
        self.pool = nn.AdaptiveAvgPool2d(1)

        # Classifier head
        self.classifier = nn.Sequential(
            nn.Linear(conv_channels[-1], fc_dim),
            nn.BatchNorm1d(fc_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(p=dropout),
            nn.Linear(fc_dim, num_classes),
        )

        # Weight initialization
        self._initialize_weights()

    def _initialize_weights(self) -> None:
        """Kaiming initialization for conv/linear layers, constant for BN."""
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
            elif isinstance(m, nn.BatchNorm2d | nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(m.weight, mode="fan_out", nonlinearity="relu")
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        x = self.pool(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    @classmethod
    def from_config(cls, config: dict) -> "CustomCNN":
        """Build a CustomCNN from the configuration dictionary."""
        cnn_cfg = config["custom_cnn"]
        return cls(
            conv_channels=cnn_cfg["conv_channels"],
            fc_dim=cnn_cfg["fc_dim"],
            dropout=cnn_cfg["dropout"],
            num_classes=cnn_cfg["num_classes"],
        )
