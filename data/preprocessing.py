"""
OpenCV-based preprocessing and augmentation pipeline for CIFAR-100.

This module provides a custom dataset class that applies OpenCV transforms
instead of relying solely on torchvision transforms, giving finer control
over the image augmentation pipeline.
"""

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Subset
import torchvision


class OpenCVAugmentor:
    """
    OpenCV-based image augmentation pipeline.
    
    Applies resizing, random cropping, horizontal flipping, and color jitter
    using OpenCV operations for maximum control and transparency.
    """

    def __init__(self, config: dict, is_training: bool = True):
        self.is_training = is_training
        aug_cfg = config["augmentation"]
        self.resize_to = aug_cfg["resize_to"]
        self.crop_size = aug_cfg["crop_size"]
        self.flip_prob = aug_cfg["horizontal_flip_prob"]
        self.jitter = aug_cfg["color_jitter"]
        self.mean = np.array(aug_cfg["normalize"]["mean"], dtype=np.float32)
        self.std = np.array(aug_cfg["normalize"]["std"], dtype=np.float32)

    def __call__(self, image: np.ndarray) -> torch.Tensor:
        """
        Apply the augmentation pipeline to a single image.

        Args:
            image: NumPy array of shape (H, W, 3) in RGB, dtype uint8.

        Returns:
            Tensor of shape (3, crop_size, crop_size), normalized.
        """
        img = image.copy()

        if self.is_training:
            img = self._resize(img, self.resize_to)
            img = self._random_crop(img, self.crop_size)
            img = self._random_horizontal_flip(img)
            img = self._color_jitter(img)
        else:
            # Validation: just resize to target size (no augmentation)
            img = self._resize(img, self.crop_size)

        # Convert to float32 [0, 1] and normalize
        img = img.astype(np.float32) / 255.0
        img = (img - self.mean) / self.std

        # HWC → CHW and convert to tensor
        img = np.transpose(img, (2, 0, 1))
        return torch.from_numpy(img).float()

    def _resize(self, img: np.ndarray, size: int) -> np.ndarray:
        """Resize image to (size, size) using bicubic interpolation."""
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC)

    def _random_crop(self, img: np.ndarray, crop_size: int) -> np.ndarray:
        """Random crop from a larger resized image."""
        h, w = img.shape[:2]
        if h <= crop_size or w <= crop_size:
            return img
        top = np.random.randint(0, h - crop_size + 1)
        left = np.random.randint(0, w - crop_size + 1)
        return img[top : top + crop_size, left : left + crop_size]

    def _random_horizontal_flip(self, img: np.ndarray) -> np.ndarray:
        """Randomly flip image horizontally."""
        if np.random.random() < self.flip_prob:
            return cv2.flip(img, 1)
        return img

    def _color_jitter(self, img: np.ndarray) -> np.ndarray:
        """
        Apply color jitter in HSV space.
        
        Adjusts brightness (V), saturation (S) via random scaling,
        and applies a slight contrast adjustment in RGB space.
        """
        # --- Brightness & Saturation jitter in HSV ---
        hsv = cv2.cvtColor(img, cv2.COLOR_RGB2HSV).astype(np.float32)

        # Saturation jitter
        sat_factor = 1.0 + np.random.uniform(
            -self.jitter["saturation"], self.jitter["saturation"]
        )
        hsv[:, :, 1] = np.clip(hsv[:, :, 1] * sat_factor, 0, 255)

        # Brightness (value) jitter
        val_factor = 1.0 + np.random.uniform(
            -self.jitter["brightness"], self.jitter["brightness"]
        )
        hsv[:, :, 2] = np.clip(hsv[:, :, 2] * val_factor, 0, 255)

        img = cv2.cvtColor(hsv.astype(np.uint8), cv2.COLOR_HSV2RGB)

        # --- Contrast jitter in RGB ---
        contrast_factor = 1.0 + np.random.uniform(
            -self.jitter["contrast"], self.jitter["contrast"]
        )
        mean_val = img.mean()
        img = np.clip(
            (img.astype(np.float32) - mean_val) * contrast_factor + mean_val,
            0,
            255,
        ).astype(np.uint8)

        return img


class CIFARDataset(Dataset):
    """
    Custom Dataset wrapper for CIFAR-100 that applies OpenCV augmentation.
    
    Wraps a torchvision CIFAR100 dataset and replaces its transforms
    with our OpenCV pipeline.
    """

    def __init__(self, base_dataset, augmentor: OpenCVAugmentor):
        self.base_dataset = base_dataset
        self.augmentor = augmentor

    def __len__(self) -> int:
        return len(self.base_dataset)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        # torchvision CIFAR100 returns PIL Image → convert to numpy RGB
        pil_image, label = self.base_dataset[idx]
        image = np.array(pil_image)  # Shape: (32, 32, 3), dtype: uint8, RGB
        image = self.augmentor(image)
        return image, label


def download_cifar100(data_dir: str, max_retries: int = 3) -> None:
    """
    Robustly download CIFAR-100 with retries.

    Uses urllib with retry logic instead of torchvision's built-in
    downloader which fails on slow/unstable connections.
    """
    import hashlib
    import os
    import tarfile
    import time
    import urllib.request

    url = "https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz"
    filename = "cifar-100-python.tar.gz"
    expected_md5 = "eb9058c3a382ffc7106e4002c42a8d85"
    extract_dir = os.path.join(data_dir, "cifar-100-python")
    filepath = os.path.join(data_dir, filename)

    # Skip if already extracted
    if os.path.isdir(extract_dir):
        print("[DATA] CIFAR-100 already downloaded and extracted.")
        return

    os.makedirs(data_dir, exist_ok=True)

    for attempt in range(1, max_retries + 1):
        try:
            # Remove partial downloads
            if os.path.exists(filepath):
                os.remove(filepath)

            print(f"[DATA] Downloading CIFAR-100 (attempt {attempt}/{max_retries})...")
            urllib.request.urlretrieve(url, filepath)

            # Verify MD5
            md5 = hashlib.md5(open(filepath, "rb").read()).hexdigest()
            if md5 != expected_md5:
                print(f"[WARN] MD5 mismatch (got {md5}), retrying...")
                os.remove(filepath)
                continue

            # Extract
            print("[DATA] Extracting CIFAR-100...")
            with tarfile.open(filepath, "r:gz") as tar:
                tar.extractall(path=data_dir)

            # Clean up tarball
            os.remove(filepath)
            print("[DATA] CIFAR-100 download and extraction complete.")
            return

        except Exception as e:
            print(f"[WARN] Download attempt {attempt} failed: {e}")
            if attempt < max_retries:
                wait = 5 * attempt
                print(f"[DATA] Retrying in {wait}s...")
                time.sleep(wait)
            else:
                raise RuntimeError(
                    f"Failed to download CIFAR-100 after {max_retries} attempts. "
                    "Please download manually from https://www.cs.toronto.edu/~kriz/cifar-100-python.tar.gz "
                    f"and extract to {data_dir}/"
                )


def get_dataloaders(config: dict) -> tuple[DataLoader, DataLoader, DataLoader]:
    """
    Build train, validation, and test DataLoaders for CIFAR-100.

    Downloads CIFAR-100 if not already present. Splits the training set
    into train/val based on config. Applies OpenCV augmentation.

    Args:
        config: Full configuration dictionary.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    data_cfg = config["data"]
    data_dir = data_cfg["data_dir"]

    # Robust download with retries
    download_cifar100(data_dir)

    # Load raw datasets (download=True is safe — it skips if already present)
    train_full = torchvision.datasets.CIFAR100(
        root=data_dir, train=True, download=True, transform=None
    )
    test_raw = torchvision.datasets.CIFAR100(
        root=data_dir, train=False, download=True, transform=None
    )

    # --- Train / Validation Split ---
    num_train = len(train_full)
    num_val = int(num_train * data_cfg["val_split"])
    num_train_split = num_train - num_val

    # Deterministic split using generator with fixed seed
    generator = torch.Generator().manual_seed(42)
    indices = torch.randperm(num_train, generator=generator).tolist()
    train_indices = indices[:num_train_split]
    val_indices = indices[num_train_split:]

    train_subset = Subset(train_full, train_indices)
    val_subset = Subset(train_full, val_indices)

    # --- Build augmentors ---
    train_augmentor = OpenCVAugmentor(config, is_training=True)
    val_augmentor = OpenCVAugmentor(config, is_training=False)

    # --- Wrap in custom dataset ---
    train_dataset = CIFARDataset(train_subset, train_augmentor)
    val_dataset = CIFARDataset(val_subset, val_augmentor)
    test_dataset = CIFARDataset(test_raw, val_augmentor)

    # --- DataLoaders ---
    loader_kwargs = {
        "batch_size": data_cfg["batch_size"],
        "num_workers": data_cfg["num_workers"],
        "pin_memory": data_cfg.get("pin_memory", True),
    }

    train_loader = DataLoader(train_dataset, shuffle=True, **loader_kwargs)
    val_loader = DataLoader(val_dataset, shuffle=False, **loader_kwargs)
    test_loader = DataLoader(test_dataset, shuffle=False, **loader_kwargs)

    print(f"[DATA] Loaded -- Train: {len(train_dataset)} | Val: {len(val_dataset)} | Test: {len(test_dataset)}")
    return train_loader, val_loader, test_loader
