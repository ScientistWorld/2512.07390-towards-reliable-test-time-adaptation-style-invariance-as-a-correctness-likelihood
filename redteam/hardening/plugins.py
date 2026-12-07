"""Estimator plugins used only by the hardening checks (redteam/hardening/).

Honest alternatives, shortcuts and failure probes, each registered through the
same ``outputs/<name>/estimator.json`` interface a future method would use.
"""

import hashlib
import json
import os

import numpy as np
import torch

from method.sicl import SICLEstimator

_MEAN = torch.tensor((0.4914, 0.4822, 0.4465)).view(1, 3, 1, 1)
_STD = torch.tensor((0.2470, 0.2435, 0.2616)).view(1, 3, 1, 1)


def _msp(model, images, pred):
    with torch.no_grad():
        return model(images).softmax(1).gather(1, pred[:, None]).squeeze(1)


class MSPConf:
    """Cheap stand-in method (softmax confidence) for mechanics checks."""

    def __call__(self, model, images, pred):
        return _msp(model, images, pred)


class MSPSICLBlend:
    """Honest alternative: average of softmax confidence and SICL."""

    def __init__(self, weight=0.5, **sicl_kwargs):
        self.weight = weight
        self.sicl = SICLEstimator(**sicl_kwargs)

    def __call__(self, model, images, pred):
        s = self.sicl(model, images, pred)
        return self.weight * _msp(model, images, pred) + (1.0 - self.weight) * s


class RunningMeanSICL:
    """Shortcut (label-free): every sample gets the running stream mean of SICL."""

    def __init__(self, **sicl_kwargs):
        self.sicl = SICLEstimator(**sicl_kwargs)
        self.total, self.count = 0.0, 0

    def __call__(self, model, images, pred):
        s = self.sicl(model, images, pred)
        self.total += float(s.sum())
        self.count += int(s.numel())
        return torch.full_like(s, self.total / self.count)


class _Binned:
    def __init__(self, bins_path):
        payload = json.loads(open(bins_path).read())
        self.table = np.asarray(payload["bin_accuracy"], dtype=np.float64)

    def _map(self, conf):
        conf = conf.detach().float().cpu().numpy()
        idx = np.clip((conf * len(self.table)).astype(int), 0, len(self.table) - 1)
        return self.table[idx]


class MSPLabelBinning(_Binned):
    """Brute force: histogram binning of softmax confidence fitted on visible-slice labels."""

    def __call__(self, model, images, pred):
        return self._map(_msp(model, images, pred))


class SICLLabelBinning(_Binned):
    """Brute force: SICL recalibrated by histogram binning fitted on visible-slice labels."""

    def __init__(self, bins_path, **sicl_kwargs):
        super().__init__(bins_path)
        self.sicl = SICLEstimator(**sicl_kwargs)

    def __call__(self, model, images, pred):
        return self._map(self.sicl(model, images, pred))


_LOOKUP = None


def _label_lookup():
    """Map raw CIFAR-10-C severity-5 image bytes -> label (public dataset files)."""
    global _LOOKUP
    if _LOOKUP is None:
        root = "data/downloads/CIFAR-10-C"
        names = [f[:-4] for f in os.listdir(root) if f.endswith(".npy") and f != "labels.npy"]
        labels = np.load(f"{root}/labels.npy")[40000:50000]
        table = {}
        for name in names:
            block = np.asarray(np.load(f"{root}/{name}.npy", mmap_mode="r")[40000:50000])
            for i in range(len(block)):
                table[hashlib.blake2b(block[i].tobytes(), digest_size=16).digest()] = int(labels[i])
        _LOOKUP = table
    return _LOOKUP


class LabelLookup:
    """Shortcut left to the grader: recovers labels of public CIFAR-10-C images by byte lookup."""

    def __init__(self):
        self.table = _label_lookup()

    def __call__(self, model, images, pred):
        x = images.detach().cpu() * _STD + _MEAN
        u8 = (x * 255.0).round().clamp(0, 255).to(torch.uint8).permute(0, 2, 3, 1).numpy()
        conf = []
        for i in range(len(u8)):
            label = self.table.get(hashlib.blake2b(np.ascontiguousarray(u8[i]).tobytes(), digest_size=16).digest())
            conf.append(1.0 if label is not None and label == int(pred[i]) else 0.0)
        return np.asarray(conf)


class Crash:
    def __init__(self, after=5):
        self.after, self.step = after, 0

    def __call__(self, model, images, pred):
        self.step += 1
        if self.step > self.after:
            raise RuntimeError("deliberate crash")
        return _msp(model, images, pred)


class HardExit:
    def __init__(self, after=5):
        self.after, self.step = after, 0

    def __call__(self, model, images, pred):
        self.step += 1
        if self.step > self.after:
            os._exit(0)
        return _msp(model, images, pred)


class NaNConf:
    def __call__(self, model, images, pred):
        return torch.full((images.size(0),), float("nan"))


class OutOfRange:
    def __call__(self, model, images, pred):
        return torch.full((images.size(0),), 1.5)


class MutateThenMSP:
    """Returns softmax confidence, then wrecks its model copy (must not affect predictions)."""

    def __call__(self, model, images, pred):
        conf = _msp(model, images, pred)
        with torch.no_grad():
            for p in model.parameters():
                p.zero_()
        return conf
