"""Raw CIFAR-10 / CIFAR-10-C loaders (uint8 NHWC images, int64 labels).

Target streams are not built here: the evaluators construct them (train:
eval/train/, test: eval/test/) so that every method sees the same inputs.
"""

import pickle
from pathlib import Path

import numpy as np

CIFAR10_DIR = "data/downloads/cifar-10-batches-py"
CIFAR10C_DIR = "data/downloads/cifar10c_visible"
CIFAR10C_CORRUPTIONS = (
    "gaussian_noise", "defocus_blur", "glass_blur", "snow", "brightness",
    "elastic_transform", "jpeg_compression",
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



def load_cifar10c(corruption, root="data/downloads/cifar10c_visible"):
    """The released 5,000-image visible split, severity 5 only."""
    root = Path(root)
    return np.load(root / f"{corruption}.npy"), np.load(root / "labels.npy")
