"""
Evaluation and visualization utilities for CIFAR-100 classification.

Generates publication-quality plots for model analysis:
- Training curves (loss & accuracy)
- Confusion matrices (full 100-class heatmap)
- Per-class precision, recall, F1
- Misclassified sample visualization
- Side-by-side model comparison
"""

import os
from pathlib import Path

import matplotlib.pyplot as plt
import matplotlib
import numpy as np
import seaborn as sns
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

# Use non-interactive backend for saving
matplotlib.use("Agg")

# --- Style Setup ---
plt.rcParams.update({
    "figure.facecolor": "#0d1117",
    "axes.facecolor": "#161b22",
    "axes.edgecolor": "#30363d",
    "axes.labelcolor": "#c9d1d9",
    "text.color": "#c9d1d9",
    "xtick.color": "#8b949e",
    "ytick.color": "#8b949e",
    "grid.color": "#21262d",
    "grid.alpha": 0.6,
    "font.family": "sans-serif",
    "font.size": 11,
    "axes.titlesize": 14,
    "axes.titleweight": "bold",
})

# Color palette
COLORS = {
    "train": "#58a6ff",      # Blue
    "val": "#f78166",         # Orange
    "cnn": "#7ee787",         # Green
    "resnet": "#d2a8ff",      # Purple
    "accent": "#ff7b72",      # Red
    "grid": "#21262d",
}


def _save_plot(fig: plt.Figure, output_dir: str, filename: str, dpi: int = 150) -> str:
    """Save a figure to the output directory."""
    os.makedirs(output_dir, exist_ok=True)
    filepath = os.path.join(output_dir, filename)
    fig.savefig(filepath, dpi=dpi, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"[PLOT] Saved: {filepath}")
    return filepath


def plot_training_curves(
    history: dict,
    model_name: str,
    output_dir: str = "./outputs",
    dpi: int = 150,
) -> str:
    """
    Plot training & validation loss and accuracy curves.

    Args:
        history: Dict with keys 'train_loss', 'train_acc', 'val_loss', 'val_acc', 'lr'.
        model_name: Model identifier for the title.
        output_dir: Directory to save the plot.
        dpi: Resolution.

    Returns:
        Path to the saved figure.
    """
    epochs = range(1, len(history["train_loss"]) + 1)

    fig, axes = plt.subplots(1, 3, figsize=(18, 5))
    fig.suptitle(f"Training Curves - {model_name}", fontsize=16, fontweight="bold", y=1.02)

    # --- Loss ---
    ax = axes[0]
    ax.plot(epochs, history["train_loss"], color=COLORS["train"], linewidth=2, label="Train", marker="o", markersize=3)
    ax.plot(epochs, history["val_loss"], color=COLORS["val"], linewidth=2, label="Val", marker="s", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss")
    ax.set_title("Loss")
    ax.legend(framealpha=0.8, edgecolor="#30363d")
    ax.grid(True, alpha=0.3)

    # --- Accuracy ---
    ax = axes[1]
    ax.plot(epochs, history["train_acc"], color=COLORS["train"], linewidth=2, label="Train", marker="o", markersize=3)
    ax.plot(epochs, history["val_acc"], color=COLORS["val"], linewidth=2, label="Val", marker="s", markersize=3)
    if "val_acc_top5" in history:
        ax.plot(epochs, history["val_acc_top5"], color=COLORS["cnn"], linewidth=1.5, linestyle="--", label="Val Top-5", marker="^", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Accuracy (%)")
    ax.set_title("Accuracy")
    ax.legend(framealpha=0.8, edgecolor="#30363d")
    ax.grid(True, alpha=0.3)

    # --- Learning Rate ---
    ax = axes[2]
    ax.plot(epochs, history["lr"], color=COLORS["resnet"], linewidth=2, marker="D", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Learning Rate")
    ax.set_title("Learning Rate Schedule")
    ax.grid(True, alpha=0.3)
    ax.ticklabel_format(style="sci", axis="y", scilimits=(0, 0))

    fig.tight_layout()
    return _save_plot(fig, output_dir, f"training_curves_{model_name}.png", dpi)


def plot_confusion_matrix(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    model_name: str,
    output_dir: str = "./outputs",
    dpi: int = 150,
    top_n_worst: int = 20,
) -> str:
    """
    Plot a confusion matrix heatmap.

    For 100 classes, generates both a full heatmap and a zoomed-in
    version showing the top_n_worst most confused classes.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        class_names: List of class name strings.
        model_name: Model identifier.
        output_dir: Directory to save.
        dpi: Resolution.
        top_n_worst: Number of worst-performing classes to zoom into.

    Returns:
        Path to saved figure.
    """
    cm = confusion_matrix(y_true, y_pred)
    cm_normalized = cm.astype("float") / (cm.sum(axis=1, keepdims=True) + 1e-8)

    # --- Full confusion matrix ---
    fig, axes = plt.subplots(1, 2, figsize=(22, 9))
    fig.suptitle(f"Confusion Matrix - {model_name}", fontsize=16, fontweight="bold", y=1.02)

    # Full 100×100 heatmap
    ax = axes[0]
    im = ax.imshow(cm_normalized, cmap="YlOrRd", aspect="auto", vmin=0, vmax=1)
    ax.set_title("Full (100 classes, normalized)")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    plt.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    # --- Zoomed: worst classes ---
    # Find classes with lowest per-class accuracy
    per_class_acc = cm_normalized.diagonal()
    worst_indices = np.argsort(per_class_acc)[:top_n_worst]
    worst_names = [class_names[i] for i in worst_indices]

    cm_worst = cm_normalized[np.ix_(worst_indices, worst_indices)]

    ax = axes[1]
    sns.heatmap(
        cm_worst,
        xticklabels=worst_names,
        yticklabels=worst_names,
        annot=True,
        fmt=".2f",
        cmap="YlOrRd",
        ax=ax,
        cbar_kws={"shrink": 0.8},
        vmin=0,
        vmax=1,
        annot_kws={"size": 7},
    )
    ax.set_title(f"Zoom: {top_n_worst} Most Confused Classes")
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.tick_params(axis="x", rotation=45, labelsize=7)
    ax.tick_params(axis="y", rotation=0, labelsize=7)

    fig.tight_layout()
    return _save_plot(fig, output_dir, f"confusion_matrix_{model_name}.png", dpi)


def plot_per_class_metrics(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    model_name: str,
    output_dir: str = "./outputs",
    dpi: int = 150,
    top_n: int = 30,
) -> str:
    """
    Plot per-class precision, recall, and F1-score.

    Shows a horizontal bar chart sorted by F1-score, displaying the
    top_n worst-performing classes to identify failure modes.

    Args:
        y_true: Ground-truth labels.
        y_pred: Predicted labels.
        class_names: List of class name strings.
        model_name: Model identifier.
        output_dir: Directory to save.
        dpi: Resolution.
        top_n: Number of classes to display (sorted by F1 ascending).

    Returns:
        Path to saved figure.
    """
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true, y_pred, average=None, zero_division=0
    )

    # Sort by F1 (ascending — worst first)
    sorted_indices = np.argsort(f1)[:top_n]
    sorted_names = [class_names[i] for i in sorted_indices]
    sorted_precision = precision[sorted_indices]
    sorted_recall = recall[sorted_indices]
    sorted_f1 = f1[sorted_indices]

    fig, ax = plt.subplots(figsize=(10, max(8, top_n * 0.35)))
    fig.suptitle(
        f"Per-Class Metrics - {model_name} (Bottom {top_n} by F1)",
        fontsize=14,
        fontweight="bold",
        y=1.01,
    )

    y_pos = np.arange(len(sorted_names))
    bar_height = 0.25

    ax.barh(y_pos - bar_height, sorted_precision, bar_height, label="Precision", color=COLORS["train"], alpha=0.85)
    ax.barh(y_pos, sorted_recall, bar_height, label="Recall", color=COLORS["val"], alpha=0.85)
    ax.barh(y_pos + bar_height, sorted_f1, bar_height, label="F1-Score", color=COLORS["cnn"], alpha=0.85)

    ax.set_yticks(y_pos)
    ax.set_yticklabels(sorted_names, fontsize=8)
    ax.set_xlabel("Score")
    ax.set_xlim(0, 1)
    ax.legend(loc="lower right", framealpha=0.8, edgecolor="#30363d")
    ax.grid(True, axis="x", alpha=0.3)
    ax.invert_yaxis()

    fig.tight_layout()
    return _save_plot(fig, output_dir, f"per_class_metrics_{model_name}.png", dpi)


def plot_top_failures(
    images: list[np.ndarray],
    true_labels: list[int],
    pred_labels: list[int],
    class_names: list[str],
    model_name: str,
    output_dir: str = "./outputs",
    dpi: int = 150,
    num_samples: int = 16,
) -> str:
    """
    Display a grid of misclassified images.

    Args:
        images: List of numpy arrays (H, W, 3) — original images (unnormalized).
        true_labels: Ground-truth label indices.
        pred_labels: Predicted label indices.
        class_names: Class name strings.
        model_name: Model identifier.
        output_dir: Directory to save.
        dpi: Resolution.
        num_samples: Number of misclassified samples to show.

    Returns:
        Path to saved figure.
    """
    # Find misclassified indices
    misclassified = [
        i for i in range(len(true_labels)) if true_labels[i] != pred_labels[i]
    ]
    # Take a random subset
    if len(misclassified) > num_samples:
        rng = np.random.default_rng(42)
        misclassified = rng.choice(misclassified, num_samples, replace=False).tolist()

    n = len(misclassified)
    cols = min(4, n)
    rows = (n + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(3.5 * cols, 3.5 * rows))
    fig.suptitle(
        f"Misclassified Samples - {model_name}",
        fontsize=14,
        fontweight="bold",
        y=1.02,
    )

    if rows == 1 and cols == 1:
        axes = np.array([axes])
    axes = np.array(axes).flatten()

    for i, idx in enumerate(misclassified):
        ax = axes[i]
        img = images[idx]
        # Ensure uint8 for display
        if img.dtype != np.uint8:
            img = (img * 255).clip(0, 255).astype(np.uint8)
        ax.imshow(img)
        true_name = class_names[true_labels[idx]]
        pred_name = class_names[pred_labels[idx]]
        ax.set_title(f"True: {true_name}\nPred: {pred_name}", fontsize=8, color=COLORS["accent"])
        ax.axis("off")

    # Hide unused axes
    for j in range(i + 1, len(axes)):
        axes[j].axis("off")

    fig.tight_layout()
    return _save_plot(fig, output_dir, f"top_failures_{model_name}.png", dpi)


def plot_model_comparison(
    histories: dict[str, dict],
    output_dir: str = "./outputs",
    dpi: int = 150,
) -> str:
    """
    Side-by-side comparison of multiple models.

    Args:
        histories: Dict mapping model_name → history dict.
        output_dir: Directory to save.
        dpi: Resolution.

    Returns:
        Path to saved figure.
    """
    model_names = list(histories.keys())
    colors = [COLORS["cnn"], COLORS["resnet"], COLORS["train"], COLORS["val"]]

    fig, axes = plt.subplots(1, 2, figsize=(14, 5))
    fig.suptitle("Model Comparison", fontsize=16, fontweight="bold", y=1.02)

    # --- Loss Comparison ---
    ax = axes[0]
    for i, name in enumerate(model_names):
        h = histories[name]
        epochs = range(1, len(h["val_loss"]) + 1)
        ax.plot(epochs, h["val_loss"], color=colors[i % len(colors)], linewidth=2, label=name, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Loss")
    ax.set_title("Validation Loss")
    ax.legend(framealpha=0.8, edgecolor="#30363d")
    ax.grid(True, alpha=0.3)

    # --- Accuracy Comparison ---
    ax = axes[1]
    for i, name in enumerate(model_names):
        h = histories[name]
        epochs = range(1, len(h["val_acc"]) + 1)
        ax.plot(epochs, h["val_acc"], color=colors[i % len(colors)], linewidth=2, label=name, marker="o", markersize=3)
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Validation Accuracy (%)")
    ax.set_title("Validation Accuracy")
    ax.legend(framealpha=0.8, edgecolor="#30363d")
    ax.grid(True, alpha=0.3)

    # --- Summary bar annotations ---
    # Add final accuracy annotations
    for i, name in enumerate(model_names):
        final_acc = histories[name]["val_acc"][-1]
        ax.annotate(
            f"{final_acc:.1f}%",
            xy=(len(histories[name]["val_acc"]), final_acc),
            xytext=(5, 5),
            textcoords="offset points",
            fontsize=10,
            fontweight="bold",
            color=colors[i % len(colors)],
        )

    fig.tight_layout()
    return _save_plot(fig, output_dir, "model_comparison.png", dpi)


def print_classification_report(
    y_true: list[int],
    y_pred: list[int],
    class_names: list[str],
    model_name: str,
) -> str:
    """Print and return a formatted classification report."""
    print(f"\n{'='*60}")
    print(f"Classification Report - {model_name}")
    print(f"{'='*60}")
    report = classification_report(
        y_true, y_pred, target_names=class_names, zero_division=0
    )
    print(report)
    return report
