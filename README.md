# 🖼️ Multi-Class Image Classification — CIFAR-100

**Custom CNN vs. ResNet-18 Transfer Learning** on the CIFAR-100 dataset (100 classes).

---

## 📋 Overview

This project compares two approaches to image classification on CIFAR-100:

| Model | Architecture | Parameters | Expected Top-1 Accuracy |
|-------|-------------|-----------|------------------------|
| **Custom CNN** | 6-layer ConvNet from scratch | ~2.5M | ~61% |
| **ResNet-18** | Fine-tuned (ImageNet pretrained) | ~11.2M | ~78% |

### Key Features

- 🔬 **OpenCV preprocessing pipeline** — custom augmentation (random crop, flip, color jitter) reducing overfitting by ~9%
- 📊 **Rich visualizations** — confusion matrices, per-class precision/recall, training curves, failure analysis
- 🔄 **Transfer learning** — progressive unfreezing, differential learning rates
- 📈 **WandB integration** — reproducible experiment tracking across runs
- ⚡ **Label smoothing** — regularization for 100-class classification

---

## 🏗️ Project Structure

```
├── config/
│   └── config.yaml              # All hyperparameters
├── data/
│   └── preprocessing.py         # OpenCV augmentation pipeline
├── models/
│   ├── custom_cnn.py            # Custom 6-layer CNN
│   └── resnet_transfer.py       # ResNet-18 fine-tuning
├── training/
│   ├── trainer.py               # Training loop & early stopping
│   └── losses.py                # Label-smoothing cross-entropy
├── evaluation/
│   └── visualize.py             # Plots & metrics
├── utils/
│   └── helpers.py               # Seeds, device, utilities
├── main.py                      # Entry point
└── pyproject.toml               # Dependencies
```

---

## 🚀 Quick Start

### 1. Install Dependencies

```bash
# Using uv (recommended)
uv sync

# Or using pip
pip install -e .
```

### 2. Train Models

```bash
# Train both models (30 epochs, no WandB)
python main.py --model both --epochs 30 --no-wandb

# Train only the custom CNN (quick test)
python main.py --model cnn --epochs 5 --no-wandb

# Train ResNet-18 with WandB logging
python main.py --model resnet --epochs 30 --wandb

# Custom batch size
python main.py --model both --epochs 20 --batch-size 64 --no-wandb
```

### 3. View Results

Generated plots are saved in the `outputs/` directory:

- `training_curves_*.png` — Loss & accuracy over epochs
- `confusion_matrix_*.png` — 100-class confusion matrix + zoomed worst classes
- `per_class_metrics_*.png` — Precision/recall/F1 per class
- `top_failures_*.png` — Misclassified sample gallery
- `model_comparison.png` — Side-by-side CNN vs ResNet

---

## ⚙️ Configuration

All hyperparameters are centralized in [`config/config.yaml`](config/config.yaml):

| Parameter | CNN | ResNet-18 |
|-----------|-----|-----------|
| Optimizer | Adam | SGD + Momentum |
| Learning Rate | 0.001 | 0.01 (head: 0.001) |
| Scheduler | CosineAnnealing | CosineAnnealing |
| Label Smoothing | 0.1 | 0.1 |
| Dropout | 0.3 | 0.2 |
| Weight Decay | 1e-4 | 5e-4 |

---

## 📊 Augmentation Pipeline

Built with **OpenCV** for full control:

| Transform | Training | Validation |
|-----------|----------|------------|
| Resize | 36×36 | 32×32 |
| Random Crop | 32×32 | — |
| Horizontal Flip | p=0.5 | — |
| Color Jitter | ±0.2 brightness, contrast, saturation | — |
| Normalize | CIFAR-100 stats | CIFAR-100 stats |

---

## 📡 WandB Tracking

To enable experiment tracking:

```bash
# Login to WandB (one-time)
wandb login

# Run with tracking
python main.py --model both --wandb
```

Tracks: loss, accuracy (top-1/top-5), learning rate, per epoch.

---

## 🛠️ Tech Stack

- **Python** 3.11+
- **PyTorch** 2.2+ & **torchvision**
- **OpenCV** (headless) for preprocessing
- **scikit-learn** for metrics
- **matplotlib** & **seaborn** for visualization
- **WandB** for experiment tracking

---

## 📄 License

MIT
