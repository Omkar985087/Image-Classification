"""
Generic training loop for CIFAR-100 models.

Supports both the custom CNN and ResNet-18 with:
- Configurable optimizers (Adam, SGD)
- Learning rate scheduling (CosineAnnealingLR)
- Early stopping
- Gradient clipping
- WandB logging
- Model checkpointing
"""

import os
import time
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from utils.helpers import format_time

# Optional WandB import
try:
    import wandb

    WANDB_AVAILABLE = True
except ImportError:
    WANDB_AVAILABLE = False


class EarlyStopping:
    """
    Early stopping to halt training when validation loss stops improving.

    Args:
        patience: Number of epochs to wait for improvement.
        min_delta: Minimum decrease in val loss to qualify as improvement.
    """

    def __init__(self, patience: int = 7, min_delta: float = 0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_loss = float("inf")
        self.should_stop = False

    def __call__(self, val_loss: float) -> bool:
        if val_loss < self.best_loss - self.min_delta:
            self.best_loss = val_loss
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                print(f"[STOP] Early stopping triggered (patience={self.patience})")
        return self.should_stop


class Trainer:
    """
    Training orchestrator for CIFAR-100 models.

    Handles the complete training loop including validation, logging,
    checkpointing, and early stopping.

    Args:
        model: The PyTorch model to train.
        criterion: Loss function.
        optimizer: Optimizer instance.
        scheduler: LR scheduler (optional).
        device: Device to train on.
        config: Full configuration dictionary.
        model_name: Identifier string ('custom_cnn' or 'resnet').
        use_wandb: Whether to log to WandB.
    """

    def __init__(
        self,
        model: nn.Module,
        criterion: nn.Module,
        optimizer: torch.optim.Optimizer,
        scheduler: torch.optim.lr_scheduler.LRScheduler | None,
        device: torch.device,
        config: dict,
        model_name: str,
        use_wandb: bool = False,
    ):
        self.model = model.to(device)
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.model_name = model_name
        self.use_wandb = use_wandb and WANDB_AVAILABLE

        train_cfg = config["training"]
        self.epochs = train_cfg["epochs"]
        self.grad_clip_norm = train_cfg.get("gradient_clip_norm", 1.0)

        # Early stopping
        es_cfg = train_cfg.get("early_stopping", {})
        self.early_stopping = None
        if es_cfg.get("enabled", False):
            self.early_stopping = EarlyStopping(
                patience=es_cfg.get("patience", 7),
                min_delta=es_cfg.get("min_delta", 0.001),
            )

        # Checkpointing
        ckpt_cfg = config.get("checkpointing", {})
        self.save_best = ckpt_cfg.get("save_best", True)
        self.save_dir = Path(ckpt_cfg.get("save_dir", "./experiments/checkpoints"))
        self.save_dir.mkdir(parents=True, exist_ok=True)
        self.best_val_acc = 0.0

        # Progressive unfreezing (ResNet only)
        self.unfreeze_epoch = config.get("resnet", {}).get("unfreeze_epoch", None)

        # Training history
        self.history = {
            "train_loss": [],
            "train_acc": [],
            "val_loss": [],
            "val_acc": [],
            "val_acc_top5": [],
            "lr": [],
        }

    def train(
        self, train_loader: DataLoader, val_loader: DataLoader
    ) -> dict:
        """
        Run the full training loop.

        Returns:
            Training history dictionary with per-epoch metrics.
        """
        print(f"\n{'='*60}")
        print(f"TRAINING {self.model_name} for {self.epochs} epochs")
        print(f"{'='*60}\n")

        total_start = time.time()

        for epoch in range(1, self.epochs + 1):
            epoch_start = time.time()

            # --- Progressive Unfreezing ---
            if (
                self.model_name == "resnet"
                and self.unfreeze_epoch
                and epoch == self.unfreeze_epoch
                and hasattr(self.model, "unfreeze_layer")
            ):
                print(f"\n[UNFREEZE] Epoch {epoch}: Progressively unfreezing layer3")
                self.model.unfreeze_layer("layer3")

            # --- Train ---
            train_loss, train_acc = self._train_epoch(train_loader, epoch)

            # --- Validate ---
            val_loss, val_acc, val_acc_top5 = self._validate(val_loader)

            # --- LR Step ---
            current_lr = self.optimizer.param_groups[0]["lr"]
            if self.scheduler:
                self.scheduler.step()

            # --- Record history ---
            self.history["train_loss"].append(train_loss)
            self.history["train_acc"].append(train_acc)
            self.history["val_loss"].append(val_loss)
            self.history["val_acc"].append(val_acc)
            self.history["val_acc_top5"].append(val_acc_top5)
            self.history["lr"].append(current_lr)

            epoch_time = time.time() - epoch_start

            # --- Print epoch summary ---
            print(
                f"Epoch [{epoch}/{self.epochs}] "
                f"| Train Loss: {train_loss:.4f} Acc: {train_acc:.2f}% "
                f"| Val Loss: {val_loss:.4f} Acc: {val_acc:.2f}% (Top5: {val_acc_top5:.2f}%) "
                f"| LR: {current_lr:.6f} "
                f"| Time: {format_time(epoch_time)}"
            )

            # --- WandB logging ---
            if self.use_wandb:
                wandb.log(
                    {
                        f"{self.model_name}/train_loss": train_loss,
                        f"{self.model_name}/train_acc": train_acc,
                        f"{self.model_name}/val_loss": val_loss,
                        f"{self.model_name}/val_acc": val_acc,
                        f"{self.model_name}/val_acc_top5": val_acc_top5,
                        f"{self.model_name}/lr": current_lr,
                        "epoch": epoch,
                    }
                )

            # --- Checkpoint best model ---
            if self.save_best and val_acc > self.best_val_acc:
                self.best_val_acc = val_acc
                self._save_checkpoint(epoch, val_acc)

            # --- Early stopping ---
            if self.early_stopping and self.early_stopping(val_loss):
                print(f"[STOP] Stopping at epoch {epoch}")
                break

        total_time = time.time() - total_start
        print(f"\n[DONE] Training complete in {format_time(total_time)}")
        print(f"[BEST] Best validation accuracy: {self.best_val_acc:.2f}%")

        return self.history

    def _train_epoch(self, train_loader: DataLoader, epoch: int) -> tuple[float, float]:
        """Run a single training epoch."""
        self.model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        pbar = tqdm(
            train_loader,
            desc=f"  Train Epoch {epoch}",
            leave=False,
            ncols=100,
        )

        for images, labels in pbar:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            # Forward pass
            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            # Backward pass
            self.optimizer.zero_grad()
            loss.backward()

            # Gradient clipping
            if self.grad_clip_norm > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), self.grad_clip_norm
                )

            self.optimizer.step()

            # Track metrics
            running_loss += loss.item() * images.size(0)
            _, predicted = outputs.max(1)
            total += labels.size(0)
            correct += predicted.eq(labels).sum().item()

            # Update progress bar
            pbar.set_postfix(
                loss=f"{loss.item():.4f}",
                acc=f"{100.0 * correct / total:.2f}%",
            )

        avg_loss = running_loss / total
        accuracy = 100.0 * correct / total
        return avg_loss, accuracy

    @torch.no_grad()
    def _validate(self, val_loader: DataLoader) -> tuple[float, float, float]:
        """Run validation and compute top-1 and top-5 accuracy."""
        self.model.eval()
        running_loss = 0.0
        correct_top1 = 0
        correct_top5 = 0
        total = 0

        for images, labels in val_loader:
            images = images.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            outputs = self.model(images)
            loss = self.criterion(outputs, labels)

            running_loss += loss.item() * images.size(0)
            total += labels.size(0)

            # Top-1
            _, pred_top1 = outputs.max(1)
            correct_top1 += pred_top1.eq(labels).sum().item()

            # Top-5
            _, pred_top5 = outputs.topk(5, dim=1)
            correct_top5 += pred_top5.eq(labels.unsqueeze(1)).any(1).sum().item()

        avg_loss = running_loss / total
        acc_top1 = 100.0 * correct_top1 / total
        acc_top5 = 100.0 * correct_top5 / total
        return avg_loss, acc_top1, acc_top5

    def _save_checkpoint(self, epoch: int, val_acc: float) -> None:
        """Save model checkpoint."""
        path = self.save_dir / f"{self.model_name}_best.pth"
        torch.save(
            {
                "epoch": epoch,
                "model_state_dict": self.model.state_dict(),
                "optimizer_state_dict": self.optimizer.state_dict(),
                "val_acc": val_acc,
            },
            path,
        )
        print(f"[SAVE] Saved best model checkpoint (acc={val_acc:.2f}%) -> {path}")

    @torch.no_grad()
    def evaluate(self, test_loader: DataLoader) -> tuple[list[int], list[int]]:
        """
        Run inference on the test set and return predictions + labels.

        Returns:
            Tuple of (all_preds, all_labels) as lists.
        """
        self.model.eval()
        all_preds = []
        all_labels = []

        for images, labels in tqdm(test_loader, desc="  Evaluating", leave=False, ncols=100):
            images = images.to(self.device, non_blocking=True)
            outputs = self.model(images)
            _, predicted = outputs.max(1)
            all_preds.extend(predicted.cpu().tolist())
            all_labels.extend(labels.tolist())

        return all_preds, all_labels


def build_optimizer(
    model: nn.Module, config: dict, model_name: str
) -> tuple[torch.optim.Optimizer, torch.optim.lr_scheduler.LRScheduler | None]:
    """
    Build optimizer and LR scheduler from config.

    For ResNet, uses differential learning rates via model.get_param_groups().

    Args:
        model: The model to optimize.
        config: Full config dictionary.
        model_name: 'custom_cnn' or 'resnet'.

    Returns:
        Tuple of (optimizer, scheduler or None).
    """
    train_cfg = config["training"][model_name]
    opt_name = train_cfg["optimizer"].lower()

    # Get parameter groups
    if model_name == "resnet" and hasattr(model, "get_param_groups"):
        resnet_cfg = config["resnet"]
        param_groups = model.get_param_groups(
            lr_backbone=resnet_cfg["lr_backbone"],
            lr_head=resnet_cfg["lr_head"],
        )
    else:
        param_groups = [
            {"params": [p for p in model.parameters() if p.requires_grad]}
        ]

    # Build optimizer
    if opt_name == "adam":
        optimizer = torch.optim.Adam(
            param_groups,
            lr=train_cfg["lr"],
            weight_decay=train_cfg.get("weight_decay", 0),
        )
    elif opt_name == "sgd":
        optimizer = torch.optim.SGD(
            param_groups,
            lr=train_cfg["lr"],
            momentum=train_cfg.get("momentum", 0.9),
            weight_decay=train_cfg.get("weight_decay", 0),
        )
    else:
        raise ValueError(f"Unknown optimizer: {opt_name}")

    # Build scheduler
    scheduler = None
    sched_name = train_cfg.get("scheduler", "").lower()
    epochs = config["training"]["epochs"]

    if sched_name == "cosine":
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epochs, eta_min=1e-6
        )
    elif sched_name == "step":
        scheduler = torch.optim.lr_scheduler.StepLR(
            optimizer, step_size=10, gamma=0.1
        )

    return optimizer, scheduler
