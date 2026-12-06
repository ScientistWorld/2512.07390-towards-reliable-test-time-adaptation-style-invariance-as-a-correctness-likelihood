"""Red-team driver: produce one prediction artifact for one target stream.

It reuses the gym's own method code (source training, TENT, MSP, MC Dropout,
SICL) and mirrors ``method.run_sicl_experiment.evaluate_stream`` step for step,
so the reference artifact is reproduced when all options are left at their
defaults.  Extra options let a red-team run change exactly one thing:

* ``--stream-seed`` vs ``--sicl-seed``: the gym ties both to ``--seed``; here
  the stream (which images arrive) can stay fixed while the SICL noise seed
  changes, so seed spread is measured on the same test samples.
* ``--train-seed`` / ``--train-epochs`` / ``--checkpoint``: retrain the source
  model (more or less training) without touching the gym checkpoint.
* ``--num-variants`` / ``--sensitivity``: SICL hyperparameters.
* ``--sicl-slot mc_softmax``: write standard MC Dropout (mean softmax prob of the
  predicted class) into the method slot instead of SICL.
"""

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import DataLoader

from data.cifar_loaders import (
    ArrayCIFAR,
    load_cifar10c,
    load_cifar10c_dynamic,
    resolve_dataset_path,
)
from method.model import CifarResNet, configure_tent, entropy_loss
from method.run_sicl_experiment import train_source
from method.sicl import mc_dropout_confidence, msp_confidence, sicl_confidence


@torch.no_grad()
def mc_softmax_confidence(model, images, num_variants=20):
    """Standard MC Dropout: average softmax over dropout samples.

    The prediction is kept equal to the deterministic prediction so only the
    confidence differs from the other estimators in the artifact.
    """
    was_training = model.training
    model.eval()
    logits = model(images)
    original_pred = logits.argmax(dim=1)
    dropout_modules = [
        m for m in model.modules() if isinstance(m, (torch.nn.Dropout, torch.nn.Dropout2d))
    ]
    for module in dropout_modules:
        module.train()
    probs = torch.zeros_like(logits)
    for _ in range(num_variants):
        probs += torch.softmax(model(images), dim=1)
    probs /= float(num_variants)
    for module in dropout_modules:
        module.eval()
    if was_training:
        model.train()
    conf = probs.gather(1, original_pred.view(-1, 1)).squeeze(1)
    return logits, conf.clamp(0.0, 1.0)


def ensure_checkpoint(args, device):
    ckpt = Path(args.checkpoint)
    if ckpt.exists():
        return
    # Train into a temporary file and rename only when all epochs finished, so a
    # killed job never resumes from a partially trained "best so far" checkpoint.
    partial = ckpt.with_name(ckpt.stem + ".partial.pt")
    if partial.exists():
        partial.unlink()
    torch.manual_seed(args.train_seed)
    np.random.seed(args.train_seed)
    ns = SimpleNamespace(
        checkpoint=str(partial),
        force_train=False,
        train_limit=0,
        batch_size=args.batch_size,
        workers=args.workers,
        dropout=args.dropout,
        lr=0.1,
        epochs=args.train_epochs,
    )
    train_source(ns, device)
    partial.rename(ckpt)


def evaluate_stream(args, device):
    c10c_root = resolve_dataset_path("cifar10c")
    if args.stream == "dynamic":
        images, labels = load_cifar10c_dynamic(
            c10c_root, severity=args.severity, limit=args.eval_limit, seed=args.stream_seed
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
    params = configure_tent(model)
    optimizer = torch.optim.SGD(params, lr=args.tent_lr, momentum=0.9)

    keys = [
        "labels", "msp_pred", "msp_conf", "mc_dropout_pred", "mc_dropout_conf",
        "sicl_pred", "sicl_conf", "sicl_gamma_style", "sicl_gamma_content",
    ]
    outputs = {k: [] for k in keys}
    for step, (batch_images, batch_labels) in enumerate(loader):
        batch_images = batch_images.to(device, non_blocking=True)
        batch_labels = batch_labels.to(device, non_blocking=True)
        model.train()
        optimizer.zero_grad(set_to_none=True)
        loss = entropy_loss(model(batch_images))
        loss.backward()
        optimizer.step()

        logits_msp, conf_msp = msp_confidence(model, batch_images)
        logits_mc, conf_mc = mc_dropout_confidence(model, batch_images, num_variants=args.mc_variants)
        logits_sicl, conf_sicl, g_style, g_content = sicl_confidence(
            model,
            batch_images,
            num_variants=args.num_variants,
            seed=args.sicl_seed + step,
            sensitivity=args.sensitivity,
            return_parts=True,
        )
        if args.sicl_slot == "mc_softmax":
            logits_alt, conf_alt = mc_softmax_confidence(model, batch_images, num_variants=args.mc_variants)
            logits_sicl, conf_sicl = logits_alt, conf_alt

        outputs["labels"].append(batch_labels.cpu().numpy())
        outputs["msp_pred"].append(logits_msp.argmax(dim=1).cpu().numpy())
        outputs["msp_conf"].append(conf_msp.cpu().numpy())
        outputs["mc_dropout_pred"].append(logits_mc.argmax(dim=1).cpu().numpy())
        outputs["mc_dropout_conf"].append(conf_mc.cpu().numpy())
        outputs["sicl_pred"].append(logits_sicl.argmax(dim=1).cpu().numpy())
        outputs["sicl_conf"].append(conf_sicl.cpu().numpy())
        outputs["sicl_gamma_style"].append(g_style.cpu().numpy())
        outputs["sicl_gamma_content"].append(g_content.cpu().numpy())

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    payload = {k: np.concatenate(v, axis=0) for k, v in outputs.items()}
    payload["metadata"] = {
        "experiment": experiment_name,
        "dataset": "CIFAR-10-C",
        "stream": args.stream,
        "corruption": args.corruption,
        "severity": args.severity,
        "adaptation": "tent",
        "num_variants": args.num_variants,
        "sensitivity": args.sensitivity,
        "batch_size": args.batch_size,
        "checkpoint": args.checkpoint,
        "stream_seed": args.stream_seed,
        "sicl_seed": args.sicl_seed,
        "sicl_slot": args.sicl_slot,
    }
    np.savez_compressed(out_dir / "predictions.npz", **payload)
    correct = payload["sicl_pred"] == payload["labels"]
    print(json.dumps({
        "phase": "redteam_driver",
        "output": str(out_dir / "predictions.npz"),
        "experiment": experiment_name,
        "accuracy": float(correct.mean()),
        "sicl_mean_conf": float(payload["sicl_conf"].mean()),
    }), flush=True)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--stream", choices=["benign", "dynamic"], required=True)
    p.add_argument("--output-dir", required=True)
    p.add_argument("--checkpoint", default="checkpoints/cifar_resnet_sicl.pt")
    p.add_argument("--train-epochs", type=int, default=12)
    p.add_argument("--train-seed", type=int, default=7)
    p.add_argument("--torch-seed", type=int, default=7)
    p.add_argument("--stream-seed", type=int, default=7)
    p.add_argument("--sicl-seed", type=int, default=7)
    p.add_argument("--batch-size", type=int, default=128)
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    p.add_argument("--tent-lr", type=float, default=0.001)
    p.add_argument("--eval-limit", type=int, default=10000)
    p.add_argument("--corruption", default="gaussian_noise")
    p.add_argument("--severity", type=int, default=5)
    p.add_argument("--num-variants", type=int, default=20)
    p.add_argument("--mc-variants", type=int, default=20)
    p.add_argument("--sensitivity", type=float, default=24.0)
    p.add_argument("--sicl-slot", choices=["sicl", "mc_softmax"], default="sicl")
    return p.parse_args()


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ensure_checkpoint(args, device)
    # Same RNG order as method.run_sicl_experiment.main -> evaluate_stream.
    torch.manual_seed(args.torch_seed)
    np.random.seed(args.torch_seed)
    evaluate_stream(args, device)


if __name__ == "__main__":
    main()
