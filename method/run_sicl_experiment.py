import argparse
import json
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cifar_loaders import (
    ArrayCIFAR,
    load_cifar10_train,
    load_cifar10_test,
    load_cifar10c,
    load_cifar10c_dynamic,
    resolve_dataset_path,
)
from method.model import CifarResNet, configure_tent, entropy_loss
from method.sicl import mc_dropout_confidence, msp_confidence, sicl_confidence


def accuracy(logits, labels):
    return (logits.argmax(dim=1) == labels).float().mean().item()


def train_source(args, device):
    ckpt_path = Path(args.checkpoint)
    if ckpt_path.exists() and not args.force_train:
        return
    cifar_root = resolve_dataset_path("cifar10")
    train_images, train_labels = load_cifar10_train(cifar_root)
    test_images, test_labels = load_cifar10_test(cifar_root)
    if args.train_limit:
        train_images = train_images[: args.train_limit]
        train_labels = train_labels[: args.train_limit]

    train_loader = DataLoader(
        ArrayCIFAR(train_images, train_labels, train=True),
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=True,
    )
    test_loader = DataLoader(
        ArrayCIFAR(test_images, test_labels, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )

    model = CifarResNet(dropout=args.dropout).to(device)
    opt = torch.optim.SGD(model.parameters(), lr=args.lr, momentum=0.9, weight_decay=5e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)
    best_acc = 0.0
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        model.train()
        for images, labels in train_loader:
            images = images.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = torch.nn.functional.cross_entropy(model(images), labels)
            loss.backward()
            opt.step()
        scheduler.step()
        model.eval()
        correct = total = 0
        with torch.no_grad():
            for images, labels in test_loader:
                images = images.to(device, non_blocking=True)
                labels = labels.to(device, non_blocking=True)
                pred = model(images).argmax(dim=1)
                correct += (pred == labels).sum().item()
                total += labels.numel()
        acc = correct / total
        if acc >= best_acc:
            best_acc = acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "clean_acc": best_acc}, ckpt_path)
        print(json.dumps({"phase": "source_train", "epoch": epoch + 1, "clean_acc": acc, "best_clean_acc": best_acc}), flush=True)


def evaluate_stream(args, device):
    c10c_root = resolve_dataset_path("cifar10c")
    if args.stream == "dynamic":
        images, labels = load_cifar10c_dynamic(
            c10c_root,
            severity=args.severity,
            limit=args.eval_limit,
            seed=args.seed,
        )
        experiment_name = "cifar10c_dynamic_tent"
    else:
        images, labels = load_cifar10c(c10c_root, args.corruption, args.severity, limit=args.eval_limit)
        experiment_name = "cifar10c_gaussian_tent"
    loader = DataLoader(
        ArrayCIFAR(images, labels, train=False),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.workers,
        pin_memory=True,
    )
    base_state = torch.load(args.checkpoint, map_location="cpu")["model"]
    model = CifarResNet(dropout=args.dropout).to(device)
    model.load_state_dict(base_state)
    if args.adapt == "tent":
        params = configure_tent(model)
        optimizer = torch.optim.SGD(params, lr=args.tent_lr, momentum=0.9)
    else:
        model.eval()
        optimizer = None

    outputs = {
        "labels": [],
        "msp_pred": [],
        "msp_conf": [],
        "mc_dropout_pred": [],
        "mc_dropout_conf": [],
        "sicl_pred": [],
        "sicl_conf": [],
        "sicl_gamma_style": [],
        "sicl_gamma_content": [],
    }

    for step, (batch_images, batch_labels) in enumerate(loader):
        batch_images = batch_images.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)
        if optimizer is not None:
            model.train()
            optimizer.zero_grad(set_to_none=True)
            loss = entropy_loss(model(batch_images))
            loss.backward()
            optimizer.step()

        logits_msp, conf_msp = msp_confidence(model, batch_images)
        logits_mc, conf_mc = mc_dropout_confidence(model, batch_images, num_variants=args.num_variants)
        logits_sicl, conf_sicl, gamma_style, gamma_content = sicl_confidence(
            model,
            batch_images,
            num_variants=args.num_variants,
            seed=args.seed + step,
            sensitivity=args.sensitivity,
            return_parts=True,
        )

        outputs["labels"].append(batch_labels.cpu().numpy())
        outputs["msp_pred"].append(logits_msp.argmax(dim=1).cpu().numpy())
        outputs["msp_conf"].append(conf_msp.cpu().numpy())
        outputs["mc_dropout_pred"].append(logits_mc.argmax(dim=1).cpu().numpy())
        outputs["mc_dropout_conf"].append(conf_mc.cpu().numpy())
        outputs["sicl_pred"].append(logits_sicl.argmax(dim=1).cpu().numpy())
        outputs["sicl_conf"].append(conf_sicl.cpu().numpy())
        outputs["sicl_gamma_style"].append(gamma_style.cpu().numpy())
        outputs["sicl_gamma_content"].append(gamma_content.cpu().numpy())

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    payload = {key: np.concatenate(value, axis=0) for key, value in outputs.items()}
    payload["metadata"] = {
        "experiment": experiment_name,
        "dataset": "CIFAR-10-C",
        "stream": args.stream,
        "corruption": args.corruption,
        "severity": args.severity,
        "adaptation": args.adapt,
        "num_variants": args.num_variants,
        "sensitivity": args.sensitivity,
        "batch_size": args.batch_size,
        "checkpoint": args.checkpoint,
    }
    np.savez_compressed(output_dir / "predictions.npz", **payload)
    print(
        json.dumps(
            {
                "phase": "target_eval",
                "output": str(output_dir / "predictions.npz"),
                "samples": int(len(labels)),
                "mc_dropout_mean_conf": float(payload["mc_dropout_conf"].mean()),
                "sicl_mean_conf": float(payload["sicl_conf"].mean()),
                "sicl_mean_gamma_style": float(payload["sicl_gamma_style"].mean()),
                "sicl_mean_gamma_content": float(payload["sicl_gamma_content"].mean()),
            }
        ),
        flush=True,
    )


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default="checkpoints/cifar_resnet_sicl.pt")
    parser.add_argument("--output-dir", default="outputs/sicl_cifar10c_gaussian_tent")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--lr", type=float, default=0.1)
    parser.add_argument("--tent-lr", type=float, default=0.001)
    parser.add_argument("--dropout", type=float, default=0.1)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--train-limit", type=int, default=0)
    parser.add_argument("--eval-limit", type=int, default=10000)
    parser.add_argument("--corruption", default="gaussian_noise")
    parser.add_argument("--stream", choices=["benign", "dynamic"], default="benign")
    parser.add_argument("--severity", type=int, default=5)
    parser.add_argument("--num-variants", type=int, default=20)
    parser.add_argument("--sensitivity", type=float, default=24.0)
    parser.add_argument("--adapt", choices=["none", "tent"], default="tent")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--force-train", action="store_true")
    return parser.parse_args()


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_source(args, device)
    evaluate_stream(args, device)


if __name__ == "__main__":
    main()
