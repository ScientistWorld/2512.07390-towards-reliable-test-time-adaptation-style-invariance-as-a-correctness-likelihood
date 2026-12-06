"""Raw CIFAR-10 / CIFAR-10-C loaders (uint8 NHWC images, int64 labels).

Target streams are not built here: the evaluators construct them (train:
eval/train/, test: eval/test/) so that every method sees the same inputs.
"""

import pickle
from pathlib import Path

import numpy as np

CIFAR10_DIR = "data/downloads/cifar-10-batches-py"
CIFAR10C_DIR = "data/downloads/CIFAR-10-C"
CIFAR10C_CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
)


def _load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_cifar10_train(root=CIFAR10_DIR):
    root = Path(root)
    parts, labels = [], []
    for idx in range(1, 6):
        batch = _load_pickle(root / f"data_batch_{idx}")
        parts.append(batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        labels.extend(batch["labels"])
    return np.ascontiguousarray(np.concatenate(parts, axis=0)), np.asarray(labels, dtype=np.int64)


def load_cifar10_test(root=CIFAR10_DIR):
    batch = _load_pickle(Path(root) / "test_batch")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return np.ascontiguousarray(images), np.asarray(batch["labels"], dtype=np.int64)


def load_cifar10c(corruption, severity=5, root=CIFAR10C_DIR):
    """All 10,000 images of one corruption at one severity, plus labels."""
    if not 1 <= severity <= 5:
        raise ValueError("CIFAR-10-C severity must be in [1, 5]")
    root = Path(root)
    start, end = (severity - 1) * 10000, severity * 10000
    images = np.load(root / f"{corruption}.npy", mmap_mode="r")[start:end]
    labels = np.load(root / "labels.npy").astype(np.int64)[start:end]
    return np.asarray(images), labels
