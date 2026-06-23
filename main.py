"""
CIFAR-100 Multi-Class Image Classification
===========================================

Entry point for training and evaluating a Custom CNN and/or ResNet-18
on the CIFAR-100 dataset.

Usage:
    python main.py --model both --epochs 30 --wandb
    python main.py --model cnn --epochs 10 --no-wandb
    python main.py --model resnet --epochs 20
"""

import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

from data.preprocessing import get_dataloaders
from models.custom_cnn import CustomCNN
from models.resnet_transfer import ResNetTransfer
from training.trainer import Trainer, build_optimizer
from training.losses import get_criterion
from evaluation.visualize import (
    plot_training_curves,
    plot_confusion_matrix,
    plot_per_class_metrics,
    plot_top_failures,
    plot_model_comparison,
    print_classification_report,
)
from utils.helpers import set_seed, get_device, count_parameters, get_cifar100_class_names


def load_config(config_path: str = "config/config.yaml") -> dict:
    """Load the YAML configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(
        description="CIFAR-100 Image Classification with CNN & Transfer Learning",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python main.py --model both --epochs 30 --wandb
  python main.py --model cnn --epochs 10 --no-wandb
  python main.py --model resnet --epochs 20 --config config/config.yaml
        """,
    )
    parser.add_argument(
        "--model",
        type=str,
        choices=["cnn", "resnet", "both"],
        default="both",
        help="Which model to train: 'cnn', 'resnet', or 'both' (default: both)",
    )
    parser.add_argument(
        "--epochs",
        type=int,
        default=None,
        help="Override number of training epochs (default: use config value)",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=None,
        help="Override batch size (default: use config value)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default="config/config.yaml",
        help="Path to config YAML file (default: config/config.yaml)",
    )
    parser.add_argument(
        "--wandb",
        action="store_true",
        default=False,
        help="Enable WandB logging",
    )
    parser.add_argument(
        "--no-wandb",
        action="store_true",
        default=False,
        help="Disable WandB logging (overrides config)",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Random seed (default: use config value)",
    )
    return parser.parse_args()


def setup_wandb(config: dict, args: argparse.Namespace) -> bool:
    """Initialize WandB if requested."""
    use_wandb = config["wandb"]["enabled"] and args.wandb and not args.no_wandb

    if use_wandb:
        try:
            import wandb

            wandb.init(
                project=config["wandb"]["project"],
                entity=config["wandb"].get("entity"),
                config=config,
                tags=config["wandb"].get("tags", []),
                name=f"{args.model}-cifar100",
            )
            print("[WANDB] Initialized successfully")
            return True
        except Exception as e:
            print(f"[WARN] WandB initialization failed: {e}")
            print("   Continuing without WandB logging.")
            return False
    else:
        print("[WANDB] Disabled")
        return False


def collect_test_images(test_loader, mean, std, num_images=500):
    """
    Collect a batch of denormalized test images for failure visualization.

    Returns numpy arrays of shape (N, H, W, 3) in uint8.
    """
    images_list = []
    labels_list = []
    count = 0

    for images, labels in test_loader:
        # Denormalize: img = img * std + mean, then clip to [0, 1]
        for i in range(images.size(0)):
            img = images[i].numpy()  # (C, H, W)
            for c in range(3):
                img[c] = img[c] * std[c] + mean[c]
            img = np.clip(img, 0, 1)
            img = np.transpose(img, (1, 2, 0))  # (H, W, C)
            img = (img * 255).astype(np.uint8)
            images_list.append(img)
            labels_list.append(labels[i].item())
            count += 1
            if count >= num_images:
                return images_list, labels_list

    return images_list, labels_list


def train_model(
    model_name: str,
    model: torch.nn.Module,
    config: dict,
    train_loader,
    val_loader,
    device: torch.device,
    use_wandb: bool,
) -> dict:
    """Train a single model and return its history."""
    print(f"\n{'#'*60}")
    print(f"# MODEL: {model_name.upper()}")
    print(f"{'#'*60}")

    model = model.to(device)
    count_parameters(model)

    # Build loss, optimizer, scheduler
    criterion = get_criterion(config, model_name)
    optimizer, scheduler = build_optimizer(model, config, model_name)

    # Train
    trainer = Trainer(
        model=model,
        criterion=criterion,
        optimizer=optimizer,
        scheduler=scheduler,
        device=device,
        config=config,
        model_name=model_name,
        use_wandb=use_wandb,
    )

    history = trainer.train(train_loader, val_loader)
    return history, trainer


def main():
    """Main entry point."""
    args = parse_args()
    config = load_config(args.config)

    # --- Apply CLI overrides ---
    if args.epochs:
        config["training"]["epochs"] = args.epochs
    if args.batch_size:
        config["data"]["batch_size"] = args.batch_size
    if args.seed:
        config["training"]["seed"] = args.seed

    # --- Setup ---
    seed = config["training"]["seed"]
    set_seed(seed)
    device = get_device()
    use_wandb = setup_wandb(config, args)

    # --- Data ---
    print("\n[DATA] Loading CIFAR-100 dataset...")
    train_loader, val_loader, test_loader = get_dataloaders(config)
    class_names = get_cifar100_class_names()

    # --- Output directory ---
    output_dir = config["output"]["plot_dir"]
    dpi = config["output"]["dpi"]
    os.makedirs(output_dir, exist_ok=True)

    # --- Normalization stats for denormalization ---
    norm_cfg = config["augmentation"]["normalize"]
    mean = norm_cfg["mean"]
    std = norm_cfg["std"]

    # --- Storage for comparison ---
    all_histories = {}
    all_trainers = {}

    # ===== TRAIN CUSTOM CNN =====
    if args.model in ("cnn", "both"):
        cnn_model = CustomCNN.from_config(config)
        history_cnn, trainer_cnn = train_model(
            "custom_cnn", cnn_model, config, train_loader, val_loader, device, use_wandb
        )
        all_histories["Custom CNN"] = history_cnn
        all_trainers["custom_cnn"] = trainer_cnn

        # Evaluate on test set
        print("\n[EVAL] Evaluating Custom CNN on test set...")
        preds_cnn, labels_cnn = trainer_cnn.evaluate(test_loader)
        test_acc_cnn = 100.0 * sum(p == l for p, l in zip(preds_cnn, labels_cnn)) / len(labels_cnn)
        print(f"[RESULT] Custom CNN Test Accuracy: {test_acc_cnn:.2f}%")

        # Visualizations
        plot_training_curves(history_cnn, "Custom_CNN", output_dir, dpi)
        plot_confusion_matrix(labels_cnn, preds_cnn, class_names, "Custom_CNN", output_dir, dpi)
        plot_per_class_metrics(labels_cnn, preds_cnn, class_names, "Custom_CNN", output_dir, dpi)
        print_classification_report(labels_cnn, preds_cnn, class_names, "Custom_CNN")

        # Failure analysis
        test_images, test_labels = collect_test_images(test_loader, mean, std, num_images=len(labels_cnn))
        # Run predictions on collected images
        plot_top_failures(test_images[:len(preds_cnn)], labels_cnn, preds_cnn, class_names, "Custom_CNN", output_dir, dpi)

    # ===== TRAIN RESNET-18 =====
    if args.model in ("resnet", "both"):
        # Need to re-seed for fair comparison
        set_seed(seed)

        resnet_model = ResNetTransfer.from_config(config)
        history_resnet, trainer_resnet = train_model(
            "resnet", resnet_model, config, train_loader, val_loader, device, use_wandb
        )
        all_histories["ResNet-18"] = history_resnet
        all_trainers["resnet"] = trainer_resnet

        # Evaluate on test set
        print("\n[EVAL] Evaluating ResNet-18 on test set...")
        preds_resnet, labels_resnet = trainer_resnet.evaluate(test_loader)
        test_acc_resnet = 100.0 * sum(p == l for p, l in zip(preds_resnet, labels_resnet)) / len(labels_resnet)
        print(f"[RESULT] ResNet-18 Test Accuracy: {test_acc_resnet:.2f}%")

        # Visualizations
        plot_training_curves(history_resnet, "ResNet-18", output_dir, dpi)
        plot_confusion_matrix(labels_resnet, preds_resnet, class_names, "ResNet-18", output_dir, dpi)
        plot_per_class_metrics(labels_resnet, preds_resnet, class_names, "ResNet-18", output_dir, dpi)
        print_classification_report(labels_resnet, preds_resnet, class_names, "ResNet-18")

        # Failure analysis
        test_images, test_labels = collect_test_images(test_loader, mean, std, num_images=len(labels_resnet))
        plot_top_failures(test_images[:len(preds_resnet)], labels_resnet, preds_resnet, class_names, "ResNet-18", output_dir, dpi)

    # ===== MODEL COMPARISON =====
    if args.model == "both" and len(all_histories) == 2:
        print("\n[COMPARE] Generating model comparison plots...")
        plot_model_comparison(all_histories, output_dir, dpi)

        # Print final comparison
        print(f"\n{'='*60}")
        print("FINAL RESULTS COMPARISON")
        print(f"{'='*60}")
        print("  Custom CNN  - Test Acc: {test_acc_cnn:.2f}%")
        print("  ResNet-18   - Test Acc: {test_acc_resnet:.2f}%")
        print("  Improvement - {test_acc_resnet - test_acc_cnn:+.2f}% with transfer learning")
        print(f"{'='*60}")

    # --- WandB cleanup ---
    if use_wandb:
        try:
            import wandb
            wandb.finish()
        except Exception:
            pass

    print(f"\n[DONE] All done! Check {output_dir}/ for generated plots.")


if __name__ == "__main__":
    main()
