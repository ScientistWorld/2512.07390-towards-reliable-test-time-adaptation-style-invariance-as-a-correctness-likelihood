"""Register the reproduced SICL estimator as ``outputs/sicl/estimator.json``.

The paper fixes N = 20 style variants and selects every calibration method's
hyperparameters by a search on one representative corruption, Gaussian noise
(appendix C.4).  SICL's only other hyperparameter is the content-noise
sensitivity n (paper value 3 for its ResNet-50/101/ViT backbones).  Without
``--sensitivity`` this script repeats the paper's search for this benchmark's
backbone: it scores a grid of n on the *visible* Gaussian-noise stream with the
visible evaluator and keeps the n with the lowest cumulative ECE.

Usage:
    python -m method.register_sicl                  # search n on visible Gaussian noise
    python -m method.register_sicl --sensitivity 3  # skip the search
"""

import argparse
import json
import shutil
import subprocess
import sys
from pathlib import Path

GRID = (1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0, 16.0, 24.0, 32.0, 48.0)
ENTRY = "method.sicl:SICLEstimator"


def spec(sensitivity, **extra):
    kwargs = {"num_variants": 20, "sensitivity": float(sensitivity), "layer": "layer1", "seed": 0}
    kwargs.update(extra)
    return {"entry": ENTRY, "kwargs": kwargs}


def write_spec(directory, payload):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "estimator.json").write_text(json.dumps(payload, indent=2) + "\n")


def search(workdir=Path("tmp/sicl_sensitivity_search")):
    shutil.rmtree(workdir, ignore_errors=True)
    registry = workdir / "registry"
    names = {}
    for n in GRID:
        name = f"n{n:g}"
        names[name] = n
        write_spec(registry / name, spec(n))
    subprocess.run([
        sys.executable, "-m", "eval.train.evaluate",
        "--registry", str(registry), "--streams", "benign_gaussian_noise",
        "--output", str(workdir / "scores.json"),
        "--raw-dir", str(workdir / "raw"), "--log-dir", str(workdir / "logs"),
    ], check=True)
    results = json.loads((workdir / "scores.json").read_text())["experiments"]["cifar10c_benign_tent"]["results"]
    table = {name: results[name] for name in names}
    best = min(table, key=lambda k: table[k]["ece_percent"])
    return names[best], table


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sensitivity", type=float, default=None)
    p.add_argument("--out-dir", default="outputs/sicl")
    args = p.parse_args()
    if args.sensitivity is None:
        sensitivity, table = search()
        record = {"protocol": "grid search on the visible Gaussian-noise stream (paper appendix C.4)",
                  "selected_sensitivity": sensitivity, "grid_scores": table}
    else:
        sensitivity = args.sensitivity
        record = {"protocol": "fixed by --sensitivity", "selected_sensitivity": sensitivity}
    write_spec(args.out_dir, spec(sensitivity))
    (Path(args.out_dir) / "selection.json").write_text(json.dumps(record, indent=2) + "\n")
    print(json.dumps(record, indent=2))


if __name__ == "__main__":
    main()
