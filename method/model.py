import torch
from torch import nn
import torch.nn.functional as F


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_planes, planes, stride=1, dropout=0.0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_planes, planes, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        self.shortcut = nn.Identity()
        if stride != 1 or in_planes != planes:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_planes, planes, 1, stride=stride, bias=False),
                nn.BatchNorm2d(planes),
            )

    def forward(self, x):
        out = F.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))
        out = out + self.shortcut(x)
        return F.relu(out)


class CifarResNet(nn.Module):
    def __init__(self, num_classes=10, width=32, blocks=(3, 3, 3), dropout=0.1):
        super().__init__()
        self.in_planes = width
        self.conv1 = nn.Conv2d(3, width, 3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(width)
        self.layer1 = self._make_layer(width, blocks[0], stride=1, dropout=dropout)
        self.layer2 = self._make_layer(width * 2, blocks[1], stride=2, dropout=dropout)
        self.layer3 = self._make_layer(width * 4, blocks[2], stride=2, dropout=dropout)
        self.fc = nn.Linear(width * 4, num_classes)

    def _make_layer(self, planes, num_blocks, stride, dropout):
        strides = [stride] + [1] * (num_blocks - 1)
        layers = []
        for stride_value in strides:
            layers.append(BasicBlock(self.in_planes, planes, stride_value, dropout=dropout))
            self.in_planes = planes
        return nn.Sequential(*layers)

    def forward_from_feature(self, feature):
        out = self.layer1(feature)
        out = self.layer2(out)
        out = self.layer3(out)
        out = F.adaptive_avg_pool2d(out, 1).flatten(1)
        return self.fc(out)

    def forward(self, x, return_feature=False, feature_override=None):
        if feature_override is None:
            feature = F.relu(self.bn1(self.conv1(x)))
        else:
            feature = feature_override
        logits = self.forward_from_feature(feature)
        if return_feature:
            return logits, feature
        return logits


def entropy_loss(logits):
    probs = torch.softmax(logits, dim=1)
    return -(probs * torch.log(probs.clamp_min(1e-8))).sum(dim=1).mean()


def configure_tent(model):
    model.train()
    model.requires_grad_(False)
    params = []
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.train()
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
            module.weight.requires_grad_(True)
            module.bias.requires_grad_(True)
            params.extend([module.weight, module.bias])
    return params
