"""
Utility helpers for reproducibility, device management, and metadata.
"""

import os
import random

import numpy as np
import torch
import torchvision


def set_seed(seed: int = 42) -> None:
    """Set random seed across all libraries for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # Deterministic convolution algorithms (may reduce speed slightly)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    os.environ["PYTHONHASHSEED"] = str(seed)


def get_device() -> torch.device:
    """Auto-detect the best available device (CUDA > MPS > CPU)."""
    if torch.cuda.is_available():
        device = torch.device("cuda")
        print(f"[GPU] Using: {torch.cuda.get_device_name(0)}")
    elif hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        device = torch.device("mps")
        print("[MPS] Using Apple MPS")
    else:
        device = torch.device("cpu")
        print("[CPU] Using CPU (training will be slow)")
    return device


def count_parameters(model: torch.nn.Module) -> dict:
    """Count total, trainable, and frozen parameters in a model."""
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen = total - trainable
    info = {
        "total": total,
        "trainable": trainable,
        "frozen": frozen,
    }
    print(f"[PARAMS] Total: {total:,} | Trainable: {trainable:,} | Frozen: {frozen:,}")
    return info


def get_cifar100_class_names() -> list[str]:
    """
    Return the 100 fine-label class names for CIFAR-100.
    Downloads the dataset metadata if not already cached.
    """
    dataset = torchvision.datasets.CIFAR100(
        root="./data/cifar100", train=True, download=True
    )
    # CIFAR100 stores class names in the `classes` attribute
    return dataset.classes


def format_time(seconds: float) -> str:
    """Format seconds into a human-readable string."""
    if seconds < 60:
        return f"{seconds:.1f}s"
    minutes = int(seconds // 60)
    secs = int(seconds % 60)
    if minutes < 60:
        return f"{minutes}m {secs}s"
    hours = int(minutes // 60)
    mins = minutes % 60
    return f"{hours}h {mins}m {secs}s"
