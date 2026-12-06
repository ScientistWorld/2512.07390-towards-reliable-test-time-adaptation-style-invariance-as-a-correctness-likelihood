"""Private copy of the benchmark's fixed source classifier for the hidden test.

Identical architecture and feature-access API to ``data/backbone.py`` (see that
file for the estimator-facing documentation).  The hidden test never imports
``data/`` so that edits there cannot change the model, the adaptation or the
predictions it scores; the checkpoint itself is verified by SHA-256 before use.
"""


from pathlib import Path

import numpy as np
import torch
from torch import nn
import torch.nn.functional as F

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)
STAGES = ("stem", "layer1", "layer2", "layer3", "layer4")
DROPOUT_P = 0.3


class BasicBlock(nn.Module):
    def __init__(self, in_planes, planes, stride=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.shortcut = nn.Sequential()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        return F.relu(out + self.shortcut(x))


class ResNet18(nn.Module):
    def __init__(self, num_classes=10, dropout=DROPOUT_P):
        super().__init__()
        self.in_planes = 64
        self.conv1 = nn.Conv2d(3, 64, 3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.layer1 = self._make_layer(64, 2, 1)
        self.layer2 = self._make_layer(128, 2, 2)
        self.layer3 = self._make_layer(256, 2, 2)
        self.layer4 = self._make_layer(512, 2, 2)
        self.dropout = nn.Dropout(dropout)
        self.dropout_p = dropout
        self.linear = nn.Linear(512, num_classes)

    def _make_layer(self, planes, num_blocks, stride):
        layers = []
        for s in [stride] + [1] * (num_blocks - 1):
            layers.append(BasicBlock(self.in_planes, planes, s))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def stem(self, x):
        return F.relu(self.bn1(self.conv1(x)))

    def forward_until(self, x, stage="layer1"):
        out = self.stem(x)
        for name in STAGES[1 : STAGES.index(stage) + 1]:
            out = getattr(self, name)(out)
        return out

    def forward_from(self, feature, stage="layer1"):
        out = feature
        for name in STAGES[STAGES.index(stage) + 1 :]:
            out = getattr(self, name)(out)
        return self.classify(self.pool(out))

    @staticmethod
    def pool(feature):
        return feature.mean(dim=(2, 3))

    def penultimate(self, x):
        return self.pool(self.forward_until(x, "layer4"))

    def classify(self, pen):
        return self.linear(self.dropout(pen))

    def forward(self, x):
        return self.classify(self.penultimate(x))


def build_model(num_classes=10):
    return ResNet18(num_classes=num_classes, dropout=DROPOUT_P)


def load_backbone(path, device="cpu"):
    state = torch.load(path, map_location="cpu")
    state = state.get("model", state)
    state = {k: (v.float() if torch.is_floating_point(v) else v) for k, v in state.items()}
    model = build_model()
    model.load_state_dict(state)
    model.eval()
    return model.to(device)


def to_input(images_u8, device="cpu"):
    """uint8 NHWC images -> normalized float NCHW tensor on ``device``."""
    x = torch.from_numpy(np.ascontiguousarray(images_u8)).to(device)
    x = x.permute(0, 3, 1, 2).float().div_(255.0)
    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)
    return (x - mean) / std

