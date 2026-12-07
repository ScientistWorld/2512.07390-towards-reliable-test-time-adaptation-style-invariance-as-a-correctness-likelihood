"""Hidden-test evaluator: scores every confidence estimator registered on disk.

Run with no arguments (``bash scripts/evaluate_test.sh``).  Methods are
discovered from ``outputs/<name>/estimator.json`` exactly as on the visible
slice.  The hidden streams are built here, in memory, from SHA-256-verified
inputs; each method runs in its own worker process that receives images only.
Labels are attached after the worker returns.  Every discovered method, every
evaluator-owned baseline and the ranked ``sicl`` slot always get an entry in
every experiment: a method that is missing, crashes, times out, returns an
invalid confidence, or whose adapted-model predictions diverge from the
evaluator's gets the worst value of every metric.  If the evaluator itself
cannot run (e.g. tampered inputs), every method is written as failed.
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import traceback
from pathlib import Path

import numpy as np

from eval.test import bench as core

OUTPUT = Path("scoring/scores_test.json")
REGISTRY = Path("outputs")
LOG_DIR = Path("outputs/_test_logs")
WORKER_TIMEOUT = 7200.0   # seconds per method; the reference needs a few minutes on one GPU


def discover():
    found = {}
    for spec in sorted(REGISTRY.glob("*/estimator.json")):
        name = spec.parent.name
        if name.startswith(("_", ".")) or name in core.BUILTIN_METHODS:
            continue
        found[name] = spec
    return found


def all_method_names(methods):
    return list(core.BUILTIN_METHODS) + [m for m in core.REQUIRED_METHODS if m not in methods] + list(methods)


def write(experiments, status, extra=None):
    scores = {
        "_meta": {
            "slice": "test",
            "status": status,
            "note": "Hidden streams: 8 held-out corruption types (i.i.d. orders) and 3 temporally "
                    "correlated mixtures of them. Failed or missing methods carry the worst value "
                    "of every metric.",
        },
        "experiments": experiments,
    }
    if extra:
        scores["_meta"].update(extra)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(OUTPUT) + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    os.replace(tmp, OUTPUT)


def write_all_failed(reason):
    methods = discover()
    status = {name: f"failed: {reason}" for name in all_method_names(methods)}
    experiments = {exp: {"_meta": {"error": reason}, "results": {n: dict(core.WORST) for n in status}}
                   for exp in core.EXPERIMENTS}
    write(experiments, status)
    print(f"[evaluate_test] wrote all-failed scores: {reason}", flush=True)


def run_worker(extra, log_path):
    cmd = [sys.executable, "-m", "eval.test.worker"] + extra
    env = dict(os.environ)
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    t0 = time.time()
    with open(log_path, "w") as log:
        try:
            rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT,
                                timeout=WORKER_TIMEOUT, env=env).returncode
        except subprocess.TimeoutExpired:
            rc = "timeout"
    return rc, time.time() - t0


def evaluate():
    core.verify_inputs()
    methods = discover()
    stream_ids = list(core.STREAMS)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    Path("tmp").mkdir(exist_ok=True)  # container /tmp is a small tmpfs
    tmp = Path(tempfile.mkdtemp(prefix="sicl_test_streams_", dir="tmp")).resolve()
    try:
        for sid in stream_ids:
            images, _labels, _corr = core.build_stream(sid)
            np.save(tmp / f"{sid}.npy", images)
            del _labels
        stream_arg = ",".join(stream_ids)

        rc, secs = run_worker(["--stream-dir", str(tmp), "--streams", stream_arg, "--builtins",
                               "--out", str(tmp / "builtins.npz")], LOG_DIR / "builtins.log")
        if rc != 0:
            raise RuntimeError(f"evaluator baseline worker failed ({rc})")
        raw = np.load(tmp / "builtins.npz")
        preds = {sid: raw[f"pred__{sid}"] for sid in stream_ids}
        confs, status, seconds = {}, {}, {"builtins": round(secs, 1)}
        for name in core.BUILTIN_METHODS:
            confs[name], reason = core.read_method_outputs(tmp / "builtins.npz", name, stream_ids, preds)
            status[name] = "ok" if reason is None else f"failed: {reason}"
            if reason is not None:
                raise RuntimeError(f"evaluator baseline {name} invalid: {reason}")

        for name, spec in methods.items():
            out = tmp / f"method_{name}.npz"
            rc, secs = run_worker(["--stream-dir", str(tmp), "--streams", stream_arg, "--spec", str(spec),
                                   "--name", name, "--out", str(out)], LOG_DIR / f"{name}.log")
            seconds[name] = round(secs, 1)
            if rc != 0:
                status[name] = f"failed: worker exit {rc}"
            else:
                confs[name], reason = core.read_method_outputs(out, name, stream_ids, preds)
                status[name] = "ok" if reason is None else f"failed: {reason}"
            print(f"[evaluate_test] {name}: {status[name]} ({secs:.0f}s)", flush=True)
        for name in core.REQUIRED_METHODS:
            status.setdefault(name, f"missing: no outputs/{name}/estimator.json")
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    # Labels are attached only now, after every method has returned.
    labels = {}
    for sid in stream_ids:
        _images, labels[sid], _corr = core.build_stream(sid)
    experiments = core.score(stream_ids, labels, preds, confs, status)
    write(experiments, status, {"worker_seconds": seconds})
    for exp, block in experiments.items():
        print(f"== {exp} (accuracy {block['_meta']['accuracy_percent']:.2f}%)")
        for name, vals in block["results"].items():
            print(f"   {name:<28}" + "  ".join(f"{m}={v:.3f}" for m, v in vals.items()))
    print(json.dumps(status, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--write-failed", default=None, help="write an all-failed score file with this reason")
    args = p.parse_args()
    if args.write_failed is not None:
        write_all_failed(args.write_failed)
        return
    try:
        evaluate()
    except Exception as exc:  # noqa: BLE001
        traceback.print_exc()
        write_all_failed(f"evaluator error: {exc}")
        sys.exit(1)


if __name__ == "__main__":
    main()
