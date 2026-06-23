"""
ResNet-18 Transfer Learning wrapper for CIFAR-100.

Loads a pretrained ResNet-18 (ImageNet weights), replaces the final FC layer,
and supports selective layer freezing and progressive unfreezing.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights


class ResNetTransfer(nn.Module):
    """
    ResNet-18 fine-tuned for CIFAR-100.

    Strategy:
        1. Load ImageNet-pretrained ResNet-18.
        2. Replace final FC layer (512 → num_classes).
        3. Freeze early layers (conv1, bn1, layer1–layer3).
        4. Train with differential learning rates (low for backbone, high for head).
        5. Optionally unfreeze more layers after N epochs (progressive unfreezing).

    Args:
        num_classes: Number of output classes.
        pretrained: Whether to use ImageNet pretrained weights.
        freeze_layers: List of layer names to freeze initially.
    """

    def __init__(
        self,
        num_classes: int = 100,
        pretrained: bool = True,
        freeze_layers: list[str] | None = None,
    ):
        super().__init__()

        # Load pretrained ResNet-18
        weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
        self.model = models.resnet18(weights=weights)

        # --- Adapt for CIFAR-100 (32x32 images) ---
        # The default ResNet conv1 is 7x7 stride 2 + maxpool stride 2,
        # which reduces 32x32 -> 8x8 immediately, destroying spatial info.
        # Replace with a 3x3 stride 1 conv and remove maxpool.
        self.model.conv1 = nn.Conv2d(
            3, 64, kernel_size=3, stride=1, padding=1, bias=False
        )
        self.model.maxpool = nn.Identity()

        # Replace the final fully connected layer
        in_features = self.model.fc.in_features
        self.model.fc = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(in_features, num_classes),
        )

        # Freeze specified layers (skip conv1 since it's newly initialized)
        if freeze_layers:
            # Remove conv1 from freeze list since we replaced it
            freeze_layers = [l for l in freeze_layers if l != "conv1"]
            self._freeze_layers(freeze_layers)

        self._frozen_layers = freeze_layers or []

    def _freeze_layers(self, layer_names: list[str]) -> None:
        """Freeze parameters in the specified layers."""
        for name, param in self.model.named_parameters():
            for layer_name in layer_names:
                if name.startswith(layer_name):
                    param.requires_grad = False
                    break

    def unfreeze_all(self) -> None:
        """Unfreeze all parameters for full fine-tuning."""
        for param in self.model.parameters():
            param.requires_grad = True
        self._frozen_layers = []
        print("[UNFREEZE] All layers unfrozen for full fine-tuning")

    def unfreeze_layer(self, layer_name: str) -> None:
        """Unfreeze a specific layer by name."""
        for name, param in self.model.named_parameters():
            if name.startswith(layer_name):
                param.requires_grad = True
        if layer_name in self._frozen_layers:
            self._frozen_layers.remove(layer_name)
        print(f"[UNFREEZE] Unfrozen: {layer_name}")

    def get_param_groups(self, lr_backbone: float, lr_head: float) -> list[dict]:
        """
        Create parameter groups with differential learning rates.

        Returns two groups:
            1. Backbone parameters (pretrained) - low LR
            2. Head parameters (new FC layer) - high LR
        """
        backbone_params = []
        head_params = []

        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if name.startswith("fc"):
                head_params.append(param)
            else:
                backbone_params.append(param)

        return [
            {"params": backbone_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head},
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    @classmethod
    def from_config(cls, config: dict) -> "ResNetTransfer":
        """Build a ResNetTransfer from the configuration dictionary."""
        resnet_cfg = config["resnet"]
        return cls(
            num_classes=resnet_cfg["num_classes"],
            pretrained=resnet_cfg["pretrained"],
            freeze_layers=resnet_cfg.get("freeze_layers"),
        )
