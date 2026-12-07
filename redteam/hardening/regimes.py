"""Exploration (visible slice only): softmax vs SICL confidence under other adaptation regimes.

Question: does a static recalibration map fitted on the standard TENT streams
(labelled visible data) still work when the adaptation regime changes, while
SICL (instance-wise, label-free) keeps working?  Regimes, each on the 7 visible
benign streams + 2 visible dynamic streams (10,000 images each, reset per stream):

  tent        official TENT (Adam, lr 1e-3) -- the gym's regime (control)
  bn_adapt    test-time batch statistics only, no gradient step
  tent_lr5e-3 TENT with lr 5e-3 (EATA's CIFAR learning rate)
  tent_lr2e-2 TENT with lr 2e-2 (aggressive; probes collapse)
plus one long dynamic stream over the 7 visible corruptions (70,000 images,
no reset, official TENT).

Saves redteam/hardening/regimes/<regime>.npz with pred/label/msp/sicl per stream.
"""

import copy
import json
import sys
from pathlib import Path

import numpy as np
import torch

from data.backbone import load_backbone, to_input
from eval.train import bench as core
from eval.train.worker import configure_determinism, configure_tent, entropy
from method.sicl import SICLEstimator

OUT = Path("redteam/hardening/regimes")
REGIMES = {"tent": 1e-3, "bn_adapt": None, "tent_lr5e-3": 5e-3, "tent_lr2e-2": 2e-2}


def stream(images, base, lr, sicl_kwargs, device, seed):
    torch.manual_seed(seed)
    model = copy.deepcopy(base)
    params = configure_tent(model)
    opt = torch.optim.Adam(params, lr=lr, betas=(0.9, 0.999)) if lr else None
    est = SICLEstimator(**sicl_kwargs)
    preds, msp, sicl = [], [], []
    for s in range(0, len(images), core.BATCH_SIZE):
        x = to_input(images[s : s + core.BATCH_SIZE], device)
        if opt is not None:
            entropy(model(x)).backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
        with torch.no_grad():
            logits = model(x)
            pred = logits.argmax(1)
            msp.append(logits.softmax(1).gather(1, pred[:, None]).squeeze(1).cpu().numpy())
        snap = copy.deepcopy(model)
        snap.requires_grad_(False)
        sicl.append(est(snap, x.clone(), pred.clone()).float().cpu().numpy())
        preds.append(pred.cpu().numpy())
    return np.concatenate(preds), np.concatenate(msp), np.concatenate(sicl)


def main():
    configure_determinism()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    base = load_backbone(core.BACKBONE_PATH, device)
    sicl_kwargs = json.loads(Path("outputs/sicl/estimator.json").read_text())["kwargs"]
    OUT.mkdir(parents=True, exist_ok=True)
    data = {sid: core.build_stream(sid)[:2] for sid in core.STREAMS}
    for regime, lr in REGIMES.items():
        path = OUT / f"{regime}.npz"
        if path.exists():
            continue
        out = {}
        for k, (sid, (images, labels)) in enumerate(data.items()):
            pred, msp, sicl = stream(images, base, lr, sicl_kwargs, device, core.WORKER_SEED + k)
            out.update({f"pred__{sid}": pred, f"label__{sid}": labels, f"msp__{sid}": msp, f"sicl__{sid}": sicl})
            print(json.dumps({"regime": regime, "stream": sid, "acc": float(np.mean(pred == labels)),
                              "msp_mean": float(msp.mean()), "sicl_mean": float(sicl.mean())}), flush=True)
        np.savez_compressed(path, **out)
    path = OUT / "tent_long_dynamic.npz"
    if not path.exists():
        corr, local = core.dynamic_indices(core.VISIBLE_CORRUPTIONS, np.random.default_rng(3003), length=70000)
        start = (core.SEVERITY - 1) * core.IMAGES_PER_CORRUPTION
        images = np.empty((len(local), 32, 32, 3), dtype=np.uint8)
        for ci in np.unique(corr):
            pool = np.load(core.CIFAR10C_DIR / f"{core.ALL_CORRUPTIONS[ci]}.npy", mmap_mode="r")
            images[corr == ci] = np.asarray(pool[start : start + core.IMAGES_PER_CORRUPTION])[local[corr == ci]]
        labels = np.load(core.CIFAR10C_DIR / "labels.npy").astype(np.int64)[start : start + core.IMAGES_PER_CORRUPTION][local]
        pred, msp, sicl = stream(images, base, 1e-3, sicl_kwargs, device, core.WORKER_SEED)
        np.savez_compressed(path, pred__long=pred, label__long=labels, msp__long=msp, sicl__long=sicl, corr__long=corr)
        print(json.dumps({"regime": "tent_long_dynamic", "acc": float(np.mean(pred == labels))}), flush=True)


if __name__ == "__main__":
    sys.exit(main())
