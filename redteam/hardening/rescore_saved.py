"""Rescore saved hidden-test raw outputs without numpy (hardening diagnostic).

Reads the raw per-sample outputs that eval/test/evaluate.py saved for the
final verification job (eval/test/results/hardening_v2/*), re-implements the
evaluator's per-stream metrics in pure Python (checked against the stored
scores_test.json values), and scores cheap post-hoc rules built from outputs
that any estimator could compute itself (SICL confidence, the adapted model's
softmax).  No method is rerun; nothing here is used by the evaluator.

Usage: python3 -m redteam.hardening.rescore_saved  (writes rescore_saved.json)
"""

import ast
import json
import math
import struct
import zipfile
from pathlib import Path

RAW = Path("eval/test/results/hardening_v2")
RUNS = Path("redteam/hardening/runs_v2")
OUT = Path("redteam/hardening/rescore_saved.json")
N_BINS, BATCH = 15, 128
EXPERIMENTS = {
    "cifar10c_benign_tent": [f"s{i:02d}" for i in range(8)],
    "cifar10c_dynamic_tent": ["s08", "s09", "s10"],
}
EDGES = [i * (1.0 / N_BINS) for i in range(N_BINS + 1)]
EDGES[-1] = 1.0


# ----------------------------------------------------------------------------- npy reader

def read_npz(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            raw = z.read(name)
            assert raw[:6] == b"\x93NUMPY"
            major = raw[6]
            if major == 1:
                hlen = struct.unpack("<H", raw[8:10])[0]
                start = 10
            else:
                hlen = struct.unpack("<I", raw[8:12])[0]
                start = 12
            header = ast.literal_eval(raw[start:start + hlen].decode("latin1"))
            assert not header["fortran_order"]
            descr = header["descr"]
            n = 1
            for s in header["shape"]:
                n *= s
            code = {"<f4": "f", "<f8": "d", "<i8": "q", "<i4": "i", "|b1": "?", "|u1": "B"}[descr]
            data = raw[start + hlen:]
            out[name[:-4]] = list(struct.unpack(f"<{n}{code}", data[: n * struct.calcsize(code)]))
    return out


# ----------------------------------------------------------------------------- metrics (as eval/test/bench.py)

def bin_index(c):
    for b in range(N_BINS):
        low, high = EDGES[b], EDGES[b + 1]
        if (low <= c <= high) if high == 1.0 else (low <= c < high):
            return b
    raise ValueError(c)


def cumulative_ece(correct, conf):
    n = len(conf)
    cnt = [0] * N_BINS
    sc = [0.0] * N_BINS
    sk = [0.0] * N_BINS
    vals = []
    i = 0
    for end in range(BATCH, n + BATCH, BATCH):
        end = min(end, n)
        while i < end:
            b = bin_index(conf[i])
            cnt[b] += 1
            sc[b] += correct[i]
            sk[b] += conf[i]
            i += 1
        ece = 0.0
        for b in range(N_BINS):
            if cnt[b]:
                ece += (cnt[b] / end) * abs(sc[b] / cnt[b] - sk[b] / cnt[b])
        vals.append(ece * 100.0)
    return sum(vals) / len(vals)


def brier(correct, conf):
    return sum((c - y) ** 2 for c, y in zip(conf, correct)) / len(conf) * 100.0


def auroc(correct, conf):
    pos = sum(correct)
    neg = len(correct) - pos
    if pos == 0 or neg == 0:
        return 50.0
    order = sorted(range(len(conf)), key=lambda k: conf[k])
    ranks = [0.0] * len(conf)
    s = 0
    while s < len(order):
        e = s + 1
        while e < len(order) and conf[order[e]] == conf[order[s]]:
            e += 1
        r = (s + e + 1) / 2.0
        for k in order[s:e]:
            ranks[k] = r
        s = e
    rsum = sum(r for r, y in zip(ranks, correct) if y)
    return (rsum - pos * (pos + 1) / 2.0) / (pos * neg) * 100.0


def stream_metrics(correct, conf):
    return {"ece_percent": cumulative_ece(correct, conf),
            "brier_score_percent": brier(correct, conf),
            "correctness_auroc_percent": auroc(correct, conf)}


def experiment_scores(correct, conf_by_stream):
    out = {}
    for exp, sids in EXPERIMENTS.items():
        rows = [stream_metrics(correct[s], conf_by_stream[s]) for s in sids]
        out[exp] = {m: sum(r[m] for r in rows) / len(rows) for m in rows[0]}
    return out


# ----------------------------------------------------------------------------- probes

def main():
    answers = read_npz(RAW / "ref_test1" / "answers.npz")
    builtins = read_npz(RAW / "ref_test1" / "builtins.npz")
    sids = sorted(answers)
    correct = {s: [1.0 if p == y else 0.0 for p, y in zip(builtins[f"pred__{s}"], answers[s])] for s in sids}
    conf = {"msp": {s: builtins[f"msp__conf__{s}"] for s in sids}}
    sicl_raw = read_npz(RAW / "ref_test1" / "method_sicl.npz")
    conf["sicl"] = {s: sicl_raw[f"sicl__conf__{s}"] for s in sids}
    for path in sorted((RAW / "variants").glob("method_*.npz")):
        name = path.stem[len("method_"):]
        raw = read_npz(path)
        conf[name] = {s: raw[f"{name}__conf__{s}"] for s in sids}

    # Check the pure-Python metrics against the evaluator's stored numbers.
    stored_ref = json.loads((RUNS / "ref_test1" / "scores_test.json").read_text())["experiments"]
    stored_var = json.loads((RUNS / "variants" / "scores_test.json").read_text())["experiments"]
    worst = 0.0
    for name in ("sicl", "msp", "better_n40", "alt_soft_style", "shortcut_constant_conf"):
        mine = experiment_scores(correct, conf[name])
        stored = stored_ref if name in stored_ref["cifar10c_benign_tent"]["results"] else stored_var
        for exp in EXPERIMENTS:
            for m, v in mine[exp].items():
                worst = max(worst, abs(v - stored[exp]["results"][name][m]))
    print(f"max |pure-python - evaluator| over checked methods: {worst:.2e}")

    # Cheap post-hoc rules any estimator could compute from its own outputs (no labels).
    probes = {}
    eps = 1e-3
    probes["probe_sicl_msp_tiebreak"] = {
        s: [min(1.0, max(0.0, c + eps * (m - 0.5))) for c, m in zip(conf["sicl"][s], conf["msp"][s])] for s in sids}
    probes["probe_sicl_times_msp_sqrt"] = {
        s: [math.sqrt(c * m) for c, m in zip(conf["sicl"][s], conf["msp"][s])] for s in sids}
    probes["probe_n40_msp_tiebreak"] = {
        s: [min(1.0, max(0.0, c + eps * (m - 0.5))) for c, m in zip(conf["better_n40"][s], conf["msp"][s])] for s in sids}
    probes["probe_avg_sicl_seeds_0_1_2"] = {
        s: [(a + b + c) / 3.0 for a, b, c in zip(conf["sicl"][s], conf["ref_seed1"][s], conf["ref_seed2"][s])] for s in sids}

    results = {}
    for name in list(conf) + list(probes):
        source = conf.get(name) or probes[name]
        results[name] = experiment_scores(correct, source)
    OUT.write_text(json.dumps({"check_max_abs_diff": worst, "results": results}, indent=2) + "\n")
    print(f"wrote {OUT}")


if __name__ == "__main__":
    main()
