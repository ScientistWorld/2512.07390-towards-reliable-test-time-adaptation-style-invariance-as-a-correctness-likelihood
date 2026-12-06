"""Train the benchmark's fixed source classifier on clean CIFAR-10.

Recipe from the paper's appendix C (following SoTTA): SGD, momentum 0.9,
cosine-annealed learning rate starting at 0.1, 200 epochs.  Weight decay 5e-4,
batch 128, random-crop (pad 4) + horizontal-flip augmentation, and dropout
p=0.3 in front of the classifier (the network's only dropout layer, used by the
MC Dropout baseline).  The last 5,000 CIFAR-10 training images are held out as
the source validation split (used by the temperature-scaling baseline) and
never trained on.  Augmentation runs on the GPU so a single CPU core is enough.

The released benchmark ships the trained weights in data/backbone/; rerunning
this script gives a statistically similar but not bit-identical model.

Usage: python -m data.train_backbone [--epochs 200] [--out data/backbone/resnet18_c10.pt]
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from data.backbone import BACKBONE_PATH, CIFAR10_MEAN, CIFAR10_STD, build_model, save_backbone
from data.cifar_loaders import load_cifar10_test, load_cifar10_train

CIFAR10_DIR = "data/downloads/cifar-10-batches-py"
NUM_TRAIN = 45000  # images [45000, 50000) are the source validation split


def gpu_augment(xb):
    """Random crop with 4-pixel zero padding + random horizontal flip, on device."""
    b = xb.size(0)
    padded = F.pad(xb, (4, 4, 4, 4))
    oy = torch.randint(0, 9, (b,), device=xb.device)
    ox = torch.randint(0, 9, (b,), device=xb.device)
    ar = torch.arange(32, device=xb.device)
    rows = (oy[:, None] + ar[None, :])[:, :, None]          # b,32,1
    cols = (ox[:, None] + ar[None, :])[:, None, :]          # b,1,32
    bidx = torch.arange(b, device=xb.device)[:, None, None]
    out = padded.permute(0, 2, 3, 1)[bidx, rows, cols]      # b,32,32,c
    out = out.permute(0, 3, 1, 2)
    flip = torch.rand(b, device=xb.device) < 0.5
    out = torch.where(flip[:, None, None, None], out.flip(3), out)
    return out.contiguous()


def evaluate(model, x_u8, y, mean, std, device, bs=1000):
    model.eval()
    correct = 0
    with torch.no_grad():
        for s in range(0, len(y), bs):
            xb = x_u8[s : s + bs].float().div(255.0)
            xb = (xb - mean) / std
            pred = model(xb).argmax(1)
            correct += (pred == y[s : s + bs]).sum().item()
    return correct / len(y)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--epochs", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--lr", type=float, default=0.1)
    p.add_argument("--weight-decay", type=float, default=5e-4)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default=BACKBONE_PATH)
    args = p.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cudnn.benchmark = True

    x_tr, y_tr = load_cifar10_train(CIFAR10_DIR)
    x_te, y_te = load_cifar10_test(CIFAR10_DIR)
    x_val, y_val = x_tr[NUM_TRAIN:], y_tr[NUM_TRAIN:]
    x_tr, y_tr = x_tr[:NUM_TRAIN], y_tr[:NUM_TRAIN]

    def to_dev(x, y):
        return (torch.from_numpy(x).permute(0, 3, 1, 2).contiguous().to(device),
                torch.from_numpy(y).long().to(device))

    x_tr, y_tr = to_dev(x_tr, y_tr)
    x_val, y_val = to_dev(x_val, y_val)
    x_te, y_te = to_dev(x_te, y_te)
    mean = torch.tensor(CIFAR10_MEAN, device=device).view(1, 3, 1, 1)
    std = torch.tensor(CIFAR10_STD, device=device).view(1, 3, 1, 1)

    model = build_model().to(device).to(memory_format=torch.channels_last)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=args.weight_decay)
    steps_per_epoch = (NUM_TRAIN + args.batch_size - 1) // args.batch_size
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs * steps_per_epoch)
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16
    if use_amp and not torch.cuda.is_bf16_supported():
        amp_dtype = torch.float16
    scaler = torch.cuda.amp.GradScaler(enabled=use_amp and amp_dtype == torch.float16)

    t0 = time.time()
    for epoch in range(args.epochs):
        model.train()
        perm = torch.randperm(NUM_TRAIN, device=device)
        total_loss = 0.0
        for s in range(0, NUM_TRAIN, args.batch_size):
            idx = perm[s : s + args.batch_size]
            xb = gpu_augment(x_tr[idx].float().div(255.0))
            xb = ((xb - mean) / std).contiguous(memory_format=torch.channels_last)
            yb = y_tr[idx]
            with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
                loss = F.cross_entropy(model(xb), yb)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward()
            scaler.step(opt)
            scaler.update()
            sched.step()
            total_loss += loss.item() * len(idx)
        if (epoch + 1) % 10 == 0 or epoch == 0 or epoch + 1 == args.epochs:
            print(json.dumps({
                "phase": "train_backbone", "epoch": epoch + 1,
                "train_loss": total_loss / NUM_TRAIN,
                "val_acc": evaluate(model, x_val, y_val, mean, std, device),
                "minutes": (time.time() - t0) / 60.0,
            }), flush=True)

    model = model.to(memory_format=torch.contiguous_format).float()
    val_acc = evaluate(model, x_val, y_val, mean, std, device)
    test_acc = evaluate(model, x_te, y_te, mean, std, device)
    save_backbone(model, args.out, extra={
        "epochs": args.epochs, "seed": args.seed, "num_train": NUM_TRAIN,
        "source_val_acc": val_acc, "clean_test_acc": test_acc,
    })
    print(json.dumps({"phase": "train_backbone_done", "out": args.out,
                      "source_val_acc": val_acc, "clean_test_acc": test_acc,
                      "minutes": (time.time() - t0) / 60.0}), flush=True)


if __name__ == "__main__":
    main()
