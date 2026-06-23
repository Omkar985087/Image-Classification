"""
Loss functions for CIFAR-100 training.

Provides label-smoothing cross-entropy to regularize predictions
across 100 classes and reduce overconfident predictions.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


class LabelSmoothingCrossEntropy(nn.Module):
    """
    Cross-entropy loss with label smoothing.

    Instead of using hard one-hot targets, distributes a small probability
    (smoothing) uniformly across all classes. This prevents the model from
    becoming overconfident and improves generalization.

    For CIFAR-100 with 100 classes, a smoothing of 0.1 means:
        - True class gets probability 0.9 + 0.1/100 = 0.901
        - Other classes each get 0.1/100 = 0.001

    Args:
        smoothing: Label smoothing factor in [0, 1]. Default: 0.1.
        reduction: Reduction method ('mean', 'sum', or 'none').
    """

    def __init__(self, smoothing: float = 0.1, reduction: str = "mean"):
        super().__init__()
        assert 0.0 <= smoothing < 1.0, f"Smoothing must be in [0, 1), got {smoothing}"
        self.smoothing = smoothing
        self.reduction = reduction

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """
        Compute label-smoothed cross-entropy loss.

        Args:
            pred: Model logits of shape (N, C).
            target: Ground-truth class indices of shape (N,).

        Returns:
            Scalar loss value.
        """
        num_classes = pred.size(-1)
        log_probs = F.log_softmax(pred, dim=-1)

        # Create smoothed target distribution
        with torch.no_grad():
            smooth_target = torch.full_like(log_probs, self.smoothing / num_classes)
            smooth_target.scatter_(1, target.unsqueeze(1), 1.0 - self.smoothing + self.smoothing / num_classes)

        # Compute loss: -sum(smooth_target * log_probs) per sample
        loss = (-smooth_target * log_probs).sum(dim=-1)

        if self.reduction == "mean":
            return loss.mean()
        elif self.reduction == "sum":
            return loss.sum()
        return loss


def get_criterion(config: dict, model_name: str) -> nn.Module:
    """
    Build the loss function from config.

    Args:
        config: Full configuration dictionary.
        model_name: Either 'custom_cnn' or 'resnet'.

    Returns:
        Loss module.
    """
    train_cfg = config["training"][model_name]
    smoothing = train_cfg.get("label_smoothing", 0.0)

    if smoothing > 0:
        print(f"[LOSS] Using LabelSmoothingCrossEntropy (smoothing={smoothing})")
        return LabelSmoothingCrossEntropy(smoothing=smoothing)
    else:
        print("[LOSS] Using standard CrossEntropyLoss")
        return nn.CrossEntropyLoss()
