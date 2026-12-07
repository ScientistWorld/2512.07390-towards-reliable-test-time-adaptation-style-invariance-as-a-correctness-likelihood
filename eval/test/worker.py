"""Hidden test: run the fixed online adaptation on hidden streams and query estimators.

One process per method (spawned by ``eval/test/evaluate.py``).  The worker only
receives images (no labels, no stream recipe).  For every
stream: reset the source model, then for each batch of 128 images
  1. one TENT step (entropy minimisation on BatchNorm affine parameters,
     Adam lr 5e-3, batch statistics),
  2. predictions = argmax of the adapted model (eval mode),
  3. confidence = estimator(model_copy, images, predictions).
The estimator never sees labels and gets a private copy of the adapted model,
so it cannot change the adaptation trajectory or the predictions.
Before the estimator is imported the worker confines itself
(``eval/test/sandbox.py``): from then on the estimator cannot read the
dataset files or the evaluator, write to evaluator-owned directories, spawn
processes or signal the evaluator.
"""

import os

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import argparse
import copy
import importlib
import json
import pickle
import sys
import traceback
import warnings
from pathlib import Path

import numpy as np
import torch
from torch import nn

from eval.test import bench as core
from eval.test.sandbox import confine
from eval.test.model import load_backbone, to_input


def configure_determinism():
    warnings.filterwarnings("once")
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.use_deterministic_algorithms(True, warn_only=True)


def configure_tent(model):
    model.eval()                      # dropout off; BN below always uses batch statistics
    model.requires_grad_(False)
    params = []
    for module in model.modules():
        if isinstance(module, nn.BatchNorm2d):
            module.track_running_stats = False
            module.running_mean = None
            module.running_var = None
            module.weight.requires_grad_(True)
            module.bias.requires_grad_(True)
            params += [module.weight, module.bias]
    return params


def entropy(logits):
    return -(logits.softmax(1) * logits.log_softmax(1)).sum(1).mean()


# ----------------------------------------------------------------------------- baselines

class MSP:
    @torch.no_grad()
    def __call__(self, model, images, pred):
        return model(images).softmax(1).gather(1, pred[:, None]).squeeze(1).clamp(0.0, 1.0)


class MCDropout:
    """Averaged softmax over stochastic passes through the backbone's dropout layer."""

    def __init__(self, p=core.MC_DROPOUT_P, samples=core.MC_DROPOUT_SAMPLES, seed=0):
        self.p, self.samples, self.seed, self.step = p, samples, seed, 0

    @torch.no_grad()
    def __call__(self, model, images, pred):
        gen = torch.Generator(device=images.device)
        gen.manual_seed(self.seed + self.step)
        self.step += 1
        pen = model.penultimate(images)
        probs = torch.zeros(pen.size(0), model.linear.out_features, device=images.device)
        for _ in range(self.samples):
            keep = (torch.rand(pen.shape, generator=gen, device=images.device) >= self.p).float()
            probs += model.linear(pen * keep / (1.0 - self.p)).softmax(1)
        return (probs / self.samples).gather(1, pred[:, None]).squeeze(1).clamp(0.0, 1.0)


class VanillaTS:
    """Single temperature fitted on held-out labelled *source* (clean CIFAR-10) data."""

    def __init__(self, temperature):
        self.t = temperature

    @torch.no_grad()
    def __call__(self, model, images, pred):
        return (model(images) / self.t).softmax(1).gather(1, pred[:, None]).squeeze(1).clamp(0.0, 1.0)


def source_validation_temperature(base, device):
    with open(core.CIFAR10_DIR / "data_batch_5", "rb") as fh:
        batch = pickle.load(fh, encoding="latin1")
    lo = core.SOURCE_VAL_RANGE[0] - 40000
    images = batch["data"].reshape(-1, 3, 32, 32).transpose(0, 2, 3, 1)[lo:]
    labels = torch.as_tensor(np.asarray(batch["labels"])[lo:], device=device)
    logits = []
    with torch.no_grad():
        for s in range(0, len(images), 500):
            logits.append(base(to_input(images[s : s + 500], device)).double())
    logits = torch.cat(logits)
    temps = torch.linspace(0.5, 5.0, 451, dtype=torch.float64, device=device)
    nll = torch.stack([nn.functional.cross_entropy(logits / t, labels) for t in temps])
    return float(temps[int(nll.argmin())])


def builtin_factories(base, device):
    temp = source_validation_temperature(base, device)
    print(json.dumps({"vanilla_ts_temperature": temp}), flush=True)
    return {
        "msp": MSP,
        "mc_dropout": lambda: MCDropout(seed=0),
        "vanilla_ts": lambda: VanillaTS(temp),
    }


def plugin_factory(spec):
    module_name, _, attr = spec["entry"].partition(":")
    if os.getcwd() not in sys.path:
        sys.path.insert(0, os.getcwd())
    factory = getattr(importlib.import_module(module_name), attr)
    kwargs = dict(spec.get("kwargs", {}))
    return lambda: factory(**kwargs)


def as_conf(value, n):
    if torch.is_tensor(value):
        value = value.detach().float().cpu().numpy()
    return core.check_confidences(value, n)


# ----------------------------------------------------------------------------- loop

def run(stream_dir, stream_ids, factories, out_path, device, base):
    out = {}
    for k, sid in enumerate(stream_ids):
        images = np.load(Path(stream_dir) / f"{sid}.npy")
        torch.manual_seed(core.WORKER_SEED + k)
        np.random.seed(core.WORKER_SEED + k)
        model = copy.deepcopy(base)
        opt = torch.optim.Adam(configure_tent(model), lr=core.TENT_LR, betas=(0.9, 0.999))
        estimators = {name: make() for name, make in factories.items()}
        preds, confs = [], {name: [] for name in factories}
        for s in range(0, len(images), core.BATCH_SIZE):
            x = to_input(images[s : s + core.BATCH_SIZE], device)
            loss = entropy(model(x))
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            with torch.no_grad():
                pred = model(x).argmax(1)
            for name, est in estimators.items():
                snapshot = copy.deepcopy(model)
                snapshot.requires_grad_(False)
                confs[name].append(as_conf(est(snapshot, x.clone(), pred.clone()), len(pred)))
            preds.append(pred.cpu().numpy())
        out[f"pred__{sid}"] = np.concatenate(preds).astype(np.int64)
        for name in factories:
            out[f"{name}__conf__{sid}"] = np.concatenate(confs[name])
        print(json.dumps({"stream": sid, "done": k + 1, "of": len(stream_ids)}), flush=True)
    np.savez(out_path, **out)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--stream-dir", required=True)
    p.add_argument("--streams", required=True, help="comma-separated stream ids")
    p.add_argument("--out", required=True)
    group = p.add_mutually_exclusive_group(required=True)
    group.add_argument("--builtins", action="store_true")
    group.add_argument("--spec")
    p.add_argument("--name", default=None)
    args = p.parse_args()

    configure_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    try:
        base = load_backbone(core.BACKBONE_PATH, device)
        if args.builtins:
            factories = builtin_factories(base, device)
        else:
            spec = json.loads(Path(args.spec).read_text())
            with torch.no_grad():   # initialise CUDA/cuDNN before confinement
                base(torch.zeros(2, 3, 32, 32, device=device))
            confine()
            factories = {args.name: plugin_factory(spec)}
        run(args.stream_dir, args.streams.split(","), factories, args.out, device, base)
    except BaseException:  # noqa: BLE001
        traceback.print_exc()
        sys.exit(1)


if __name__ == "__main__":
    main()
