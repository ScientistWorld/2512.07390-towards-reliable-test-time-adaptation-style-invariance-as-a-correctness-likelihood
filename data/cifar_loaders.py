import os
import pickle
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


CIFAR10_MEAN = torch.tensor([0.4914, 0.4822, 0.4465]).view(3, 1, 1)
CIFAR10_STD = torch.tensor([0.2470, 0.2435, 0.2616]).view(3, 1, 1)
CIFAR10C_CORRUPTIONS = (
    "gaussian_noise",
    "shot_noise",
    "impulse_noise",
    "defocus_blur",
    "glass_blur",
    "motion_blur",
    "zoom_blur",
    "snow",
    "frost",
    "fog",
    "brightness",
    "contrast",
    "elastic_transform",
    "pixelate",
    "jpeg_compression",
)


class ArrayCIFAR(Dataset):
    def __init__(self, images, labels, train=False):
        self.images = images
        self.labels = labels.astype(np.int64)
        self.train = train

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, index):
        image = torch.from_numpy(self.images[index]).float().permute(2, 0, 1) / 255.0
        if self.train:
            image = self._augment(image)
        image = (image - CIFAR10_MEAN) / CIFAR10_STD
        return image, int(self.labels[index])

    @staticmethod
    def _augment(image):
        image = torch.nn.functional.pad(image.unsqueeze(0), (4, 4, 4, 4), mode="reflect").squeeze(0)
        top = torch.randint(0, 9, (1,)).item()
        left = torch.randint(0, 9, (1,)).item()
        image = image[:, top : top + 32, left : left + 32]
        if torch.rand(()) < 0.5:
            image = torch.flip(image, dims=[2])
        return image


def _load_pickle(path):
    with open(path, "rb") as handle:
        return pickle.load(handle, encoding="latin1")


def load_cifar10_train(root):
    root = Path(root)
    parts = []
    labels = []
    for idx in range(1, 6):
        batch = _load_pickle(root / f"data_batch_{idx}")
        parts.append(batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1))
        labels.extend(batch["labels"])
    return np.concatenate(parts, axis=0), np.asarray(labels, dtype=np.int64)


def load_cifar10_test(root):
    batch = _load_pickle(Path(root) / "test_batch")
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)
    return images, np.asarray(batch["labels"], dtype=np.int64)


def load_cifar10c(root, corruption="gaussian_noise", severity=5, limit=None):
    root = Path(root)
    images = np.load(root / f"{corruption}.npy")
    labels = np.load(root / "labels.npy").astype(np.int64)
    if severity < 1 or severity > 5:
        raise ValueError("CIFAR-10-C severity must be in [1, 5]")
    start = (severity - 1) * 10000
    end = severity * 10000
    images = images[start:end]
    labels = labels[start:end]
    if limit is not None:
        images = images[:limit]
        labels = labels[:limit]
    return images, labels


def load_cifar10c_dynamic(root, severity=5, limit=10000, seed=7, min_block=64, max_block=512):
    """Build a temporally correlated stream over all CIFAR-10-C corruptions.

    The paper's dynamic stream samples corruption types with temporal
    correlation from a Dirichlet process. This reproducible approximation draws
    a stream-level corruption mixture from a symmetric Dirichlet distribution,
    then emits contiguous blocks whose corruption identities follow that
    mixture. Labels come from CIFAR-10-C's aligned label file.
    """
    if limit is None:
        limit = 10000
    root = Path(root)
    rng = np.random.default_rng(seed)
    mixture = rng.dirichlet(np.ones(len(CIFAR10C_CORRUPTIONS)))
    labels_all = np.load(root / "labels.npy").astype(np.int64)
    start = (severity - 1) * 10000
    end = severity * 10000
    labels_slice = labels_all[start:end]

    parts = []
    label_parts = []
    used = {name: set() for name in CIFAR10C_CORRUPTIONS}
    remaining = limit
    while remaining > 0:
        corruption = rng.choice(CIFAR10C_CORRUPTIONS, p=mixture)
        block_size = int(rng.integers(min_block, max_block + 1))
        block_size = min(block_size, remaining)
        available = np.setdiff1d(np.arange(10000), np.fromiter(used[corruption], dtype=np.int64), assume_unique=False)
        if len(available) < block_size:
            used[corruption].clear()
            available = np.arange(10000)
        local_indices = rng.choice(available, size=block_size, replace=False)
        used[corruption].update(int(i) for i in local_indices)
        corrupted = np.load(root / f"{corruption}.npy", mmap_mode="r")
        parts.append(np.asarray(corrupted[start:end][local_indices]))
        label_parts.append(labels_slice[local_indices])
        remaining -= block_size

    return np.concatenate(parts, axis=0), np.concatenate(label_parts, axis=0)


def resolve_dataset_path(name):
    candidates = []
    if name == "cifar10":
        candidates = [
            "data/downloads/cifar-10-batches-py",
            "data/downloads/cifar-10",
            "/home/user/shared/datasets/cifar-10",
        ]
    elif name == "cifar10c":
        candidates = [
            "data/downloads/CIFAR-10-C",
            "/home/user/shared/datasets/CIFAR-10-C",
            "/home/user/shared/datasets/cifar-10-c",
        ]
    for candidate in candidates:
        if os.path.exists(candidate):
            return candidate
    raise FileNotFoundError(f"Could not find {name}; checked {candidates}")
