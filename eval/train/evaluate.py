"""Visible-slice evaluator: scores every confidence estimator registered on disk.

A method registers itself with ``outputs/<name>/estimator.json``::

    {"entry": "package.module:FactoryOrClass", "kwargs": {...}}

The evaluator builds the visible target streams, runs the fixed online
adaptation once per method in a separate worker process, asks the estimator
for a confidence per sample, and only then attaches the labels and computes
the metrics.  The evaluator-owned baselines (msp, mc_dropout, vanilla_ts) are
always scored; a method that crashes or returns invalid confidences
gets the worst value of every metric, as does the ranked ``sicl`` slot when no
estimator is registered under that name.

Usage:
    python -m eval.train.evaluate [--output scoring/scores_train.json]
        [--methods a,b] [--streams s1,s2] [--registry outputs]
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

from eval.train import bench as core


def discover(registry):
    found = {}
    root = Path(registry)
    for directory in sorted(root.iterdir()) if root.exists() else []:
        if not directory.is_dir():
            continue
        name = directory.name
        spec = directory / "estimator.json"
        if name.startswith(("_", ".")):
            continue
        if name in core.BUILTIN_METHODS:
            print(f"[evaluate] ignoring {spec}: '{name}' is an evaluator-owned baseline", flush=True)
            continue
        found[name] = spec
    return found


def run_worker(extra, log_path):
    cmd = [sys.executable, "-m", "eval.train.worker"] + extra
    env = dict(os.environ)
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    t0 = time.time()
    with open(log_path, "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    return rc, time.time() - t0


def write(output, experiments, status, seconds=None):
    payload = {"_meta": {"slice": "train", "status": status,
                "worker_seconds": seconds or {},
                "note": "Disjoint visible images and corruptions. Failed, missing and pending "
                        "methods carry worst values in every metric."}, "experiments": experiments}
    Path(output).parent.mkdir(parents=True, exist_ok=True)
    tmp_out = Path(str(output) + ".tmp")
    tmp_out.write_text(json.dumps(payload, indent=2))
    os.replace(tmp_out, output)


def failed_experiments(names, reason):
    return {exp: {"_meta": {"error": reason},
                  "results": {n: dict(core.WORST) for n in names}}
            for exp in core.EXPERIMENTS}


def evaluate(args):
    methods = discover(args.registry)
    if args.methods:
        methods = {k: v for k, v in methods.items() if k in args.methods.split(",")}
    names = list(core.BUILTIN_METHODS) + list(core.REQUIRED_METHODS) + list(methods)
    status = dict.fromkeys(names, "pending: not scored yet")
    write(args.output, failed_experiments(status, "pending"), status)
    try:
        return run(args, methods, status)
    except Exception as exc:
        traceback.print_exc()
        status = dict.fromkeys(names, f"failed: evaluator error: {exc}")
        write(args.output, failed_experiments(status, str(exc)), status)
        raise


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", default="scoring/scores_train.json")
    p.add_argument("--registry", default="outputs")
    p.add_argument("--methods", default="", help="comma-separated subset of registered methods")
    p.add_argument("--streams", default="", help="comma-separated subset of stream ids")
    p.add_argument("--raw-dir", default="outputs/_train_raw")
    p.add_argument("--log-dir", default="outputs/_train_logs")
    args = p.parse_args()
    evaluate(args)


def run(args, methods, status):

    stream_ids = [s for s in core.STREAMS if not args.streams or s in args.streams.split(",")]
    log_dir = Path(args.log_dir)
    log_dir.mkdir(parents=True, exist_ok=True)
    Path("tmp").mkdir(exist_ok=True)  # container /tmp is a small tmpfs
    tmp = Path(tempfile.mkdtemp(prefix="sicl_train_streams_", dir="tmp")).resolve()
    try:
        labels = {}
        for sid in stream_ids:
            images, labels[sid], _ = core.build_stream(sid)
            np.save(tmp / f"{sid}.npy", images)
        stream_arg = ",".join(stream_ids)

        rc, secs = run_worker(["--stream-dir", str(tmp), "--streams", stream_arg, "--builtins",
                               "--out", str(tmp / "builtins.npz")], log_dir / "builtins.log")
        if rc != 0:
            raise RuntimeError(f"builtin worker failed ({rc}); see {log_dir / 'builtins.log'}")
        raw = np.load(tmp / "builtins.npz")
        preds = {sid: raw[f"pred__{sid}"] for sid in stream_ids}
        confs, seconds = {}, {"builtins": round(secs, 1)}
        for name in core.BUILTIN_METHODS:
            confs[name], reason = core.read_method_outputs(tmp / "builtins.npz", name, stream_ids, preds)
            if reason is not None:
                raise RuntimeError(f"evaluator baseline {name} invalid: {reason}")
            status[name] = "ok"
        for name in core.REQUIRED_METHODS:
            if name not in methods:
                status[name] = f"missing: no outputs/{name}/estimator.json"
        write(args.output, core.score(stream_ids, labels, preds, confs, status), status, seconds)

        for name, spec in methods.items():
            out = tmp / f"method_{name}.npz"
            rc, secs = run_worker(["--stream-dir", str(tmp), "--streams", stream_arg, "--spec", str(spec),
                                   "--name", name, "--out", str(out)], log_dir / f"{name}.log")
            seconds[name] = round(secs, 1)
            if rc != 0:
                status[name] = f"failed: worker exit {rc} (see {log_dir / (name + '.log')})"
            else:
                confs[name], reason = core.read_method_outputs(out, name, stream_ids, preds)
                status[name] = "ok" if reason is None else f"failed: {reason}"
            write(args.output, core.score(stream_ids, labels, preds, confs, status), status, seconds)
            print(f"[evaluate] {name}: {status[name]} ({secs:.0f}s)", flush=True)
        for name in core.REQUIRED_METHODS:
            if name not in methods:
                status[name] = "missing: no outputs/%s/estimator.json" % name

        experiments = core.score(stream_ids, labels, preds, confs, status)

        raw_dir = Path(args.raw_dir)
        raw_dir.mkdir(parents=True, exist_ok=True)
        for name in status:
            if status[name] != "ok":
                continue
            payload = {}
            for sid in stream_ids:
                payload[f"conf__{sid}"] = confs[name][sid]
                payload[f"pred__{sid}"] = preds[sid]
                payload[f"label__{sid}"] = labels[sid]
            np.savez_compressed(raw_dir / f"{name}.npz", **payload)
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

    write(args.output, experiments, status, seconds)
    for exp, block in experiments.items():
        print(f"== {exp} (accuracy {block['_meta']['accuracy_percent']:.2f}%)")
        for name, vals in block["results"].items():
            print(f"   {name:<28}" + "  ".join(f"{m}={v:.3f}" for m, v in vals.items()))
    print(json.dumps(status, indent=1))


if __name__ == "__main__":
    main()
