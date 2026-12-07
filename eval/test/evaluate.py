"""Hidden-test evaluator: scores every confidence estimator registered on disk.

Run with no arguments (``bash scripts/evaluate_test.sh``).  Methods are
discovered from non-reserved ``outputs/<name>/`` directories exactly as on the visible
slice, including incomplete registries.  The hidden streams are built here, in memory, from SHA-256-verified
inputs; each method runs in its own confined worker process that receives
images only (eval/test/sandbox.py: it cannot read the label files, write to
evaluator-owned directories or signal the evaluator).  Labels are read, after
re-verifying their hash, only once that worker has returned.  The ranked slot
runs first and the score file is rewritten after every method; a method not
scored yet carries the worst values, so a run killed part-way fails closed.
Every discovered method, every evaluator-owned baseline and the ranked
``sicl`` slot always get an entry in every experiment: a method that is missing, crashes, never returns, returns an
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
from eval.test import sandbox

OUTPUT = Path("scoring/scores_test.json")
REGISTRY = Path("outputs")
LOG_DIR = Path("outputs/_test_logs")
RAW_DIR = Path("eval/test/results/latest")
# No wall-clock limit anywhere in a method's path, so no score depends on machine load.  A
# method that never returns leaves the provisional all-worst entry in place (fail-closed).


def discover():
    """Registered methods, the ranked slot(s) first, then the rest in name order."""
    found = {}
    for directory in sorted(REGISTRY.iterdir()) if REGISTRY.exists() else []:
        if not directory.is_dir():
            continue
        name = directory.name
        if name.startswith(("_", ".")) or name in core.BUILTIN_METHODS:
            continue
        # An incomplete/legacy submission is a failed method, never an omitted one.
        found[name] = directory / "estimator.json"
    first = [n for n in core.REQUIRED_METHODS if n in found]
    return {n: found[n] for n in first + [n for n in found if n not in first]}


def all_method_names(methods):
    return list(core.BUILTIN_METHODS) + [m for m in core.REQUIRED_METHODS if m not in methods] + list(methods)


def write(experiments, status, extra=None):
    scores = {
        "_meta": {
            "slice": "test",
            "status": status,
            "note": "Hidden streams: 8 held-out corruption types (i.i.d. orders) and 3 temporally "
                    "correlated mixtures of them. Failed, missing or not-yet-scored methods carry "
                    "the worst value of every metric.",
            "estimator_sandbox": f"landlock ABI {sandbox.landlock_abi()} + audit hook"
                                 if sandbox.landlock_abi() else "audit hook only (no Landlock in this kernel)",
        },
        "experiments": experiments,
    }
    if extra:
        scores["_meta"].update(extra)
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(OUTPUT) + ".tmp")
    tmp.write_text(json.dumps(scores, indent=2))
    os.replace(tmp, OUTPUT)


def worst_experiments(names, reason):
    return {exp: {"_meta": {"error": reason}, "results": {n: dict(core.WORST) for n in names}}
            for exp in core.EXPERIMENTS}


def write_all_failed(reason):
    methods = discover()
    status = {name: f"failed: {reason}" for name in all_method_names(methods)}
    write(worst_experiments(status, reason), status)
    print(f"[evaluate_test] wrote all-failed scores: {reason}", flush=True)


def run_worker(extra, log_path):
    cmd = [sys.executable, "-m", "eval.test.worker"] + extra
    env = dict(os.environ)
    env["PYTHONPATH"] = os.getcwd() + os.pathsep + env.get("PYTHONPATH", "")
    env.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    t0 = time.time()
    with open(log_path, "w") as log:
        rc = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, env=env).returncode
    return rc, time.time() - t0


def score_now(stream_ids, preds, confs, status, seconds):
    """Attach labels (after the workers that produced `confs` have returned), score, write."""
    labels = {sid: core.stream_labels(sid) for sid in stream_ids}
    experiments = core.score(stream_ids, labels, preds, confs, status)
    del labels
    write(experiments, status, {"worker_seconds": seconds})
    return experiments


def evaluate():
    core.verify_inputs()
    methods = discover()
    stream_ids = list(core.STREAMS)
    names = all_method_names(methods)
    # Until a method has been scored it carries the worst values, so a run that is
    # killed part-way leaves a fail-closed score file.
    status = {n: "pending: not scored yet" for n in names}
    write(worst_experiments(names, "pending"), status)
    LOG_DIR.mkdir(parents=True, exist_ok=True)
    shutil.rmtree(RAW_DIR, ignore_errors=True)
    RAW_DIR.mkdir(parents=True)
    Path("tmp").mkdir(exist_ok=True)  # container /tmp is a small tmpfs
    tmp = Path(tempfile.mkdtemp(prefix="sicl_test_streams_", dir="tmp")).resolve()
    try:
        for sid in stream_ids:
            np.save(tmp / f"{sid}.npy", core.build_images(sid))
        stream_arg = ",".join(stream_ids)

        rc, secs = run_worker(["--stream-dir", str(tmp), "--streams", stream_arg, "--builtins",
                               "--out", str(tmp / "builtins.npz")], LOG_DIR / "builtins.log")
        if rc != 0:
            raise RuntimeError(f"evaluator baseline worker failed ({rc})")
        raw = np.load(tmp / "builtins.npz")
        shutil.copy2(tmp / "builtins.npz", RAW_DIR / "builtins.npz")
        preds = {sid: np.array(raw[f"pred__{sid}"]) for sid in stream_ids}
        confs, seconds = {}, {"builtins": round(secs, 1)}
        for name in core.BUILTIN_METHODS:
            confs[name], reason = core.read_method_outputs(tmp / "builtins.npz", name, stream_ids, preds)
            if reason is not None:
                raise RuntimeError(f"evaluator baseline {name} invalid: {reason}")
            status[name] = "ok"
        for name in core.REQUIRED_METHODS:
            if name not in methods:
                status[name] = f"missing: no outputs/{name}/estimator.json"
        experiments = score_now(stream_ids, preds, confs, status, seconds)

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
            if status[name] == "ok":
                shutil.copy2(out, RAW_DIR / f"method_{name}.npz")
            print(f"[evaluate_test] {name}: {status[name]} ({secs:.0f}s)", flush=True)
            experiments = score_now(stream_ids, preds, confs, status, seconds)
        # Private diagnostic outputs support paired checks without rerunning a method.
        # Answers are never put in the worker's input directory.
        np.savez_compressed(RAW_DIR / "answers.npz",
                            **{sid: core.stream_labels(sid) for sid in stream_ids})
    finally:
        shutil.rmtree(tmp, ignore_errors=True)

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
