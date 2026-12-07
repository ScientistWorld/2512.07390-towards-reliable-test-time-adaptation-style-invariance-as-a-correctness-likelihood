"""Paired block bootstrap of the hidden-test comparisons (hardening diagnostic).

No method is rerun: the final verification job saved every method's raw hidden-
test confidences, the evaluator's predictions and the answers under
eval/test/results/hardening_v2/.  Each Bayesian-bootstrap replicate draws one
exponential weight per arriving 128-image batch of a stream and applies the
same weights to the reference and to every compared method, keeping the
prefix order that cumulative ECE depends on.  Bins follow eval/test/bench.py
exactly (checked: unit weights reproduce the evaluator's numbers).

Output: redteam/hardening/paired_summary.json with, per compared method, the
95% interval and the fraction of replicates above the reference of
  raw  = sum_exp w * sum_metric |coef| * oriented improvement
  norm = same, each improvement divided by the honest-cohort spread that
         redteam/hardening/summarize.py uses,
plus per-experiment, per-metric oriented-improvement intervals.
"""
import json
import statistics
from pathlib import Path

import numpy as np

from eval.test import bench

ROOT = Path("eval/test/results/hardening_v2")
RUNS = Path("redteam/hardening/runs_v2")
OUT = Path("redteam/hardening/paired_summary.json")
METRICS = tuple(bench.METRICS)
EDGES = np.linspace(0.0, 1.0, bench.N_BINS + 1)
NREP = 1000
COMPARED = ("ref_seed1", "ref_seed2", "better_n40", "better_n40_seed1", "better_n40_seed2", "better_n80",
            "alt_soft_style", "bruteforce_sicl_label_binning", "weaker_mu_only")
# Same honest cohort as summarize.py (completed honest runs; weaker_layer4 not run here).
HONEST = ("sicl", "ref_seed1", "ref_seed2", "better_n40", "better_n40_seed1", "better_n40_seed2", "better_n80",
          "alt_soft_style", "alt_msp_sicl_blend", "weaker_no_relaxation", "weaker_n5", "weaker_mu_only",
          "msp", "mc_dropout", "vanilla_ts")


def bins_of(conf):
    # bench: bin b iff EDGES[b] <= c < EDGES[b+1], the last bin closed at 1.0
    return np.clip(np.searchsorted(EDGES, conf, side="right") - 1, 0, bench.N_BINS - 1)


def weighted_metrics(correct, conf, weights):
    correct = np.asarray(correct, dtype=np.float64)
    conf = np.asarray(conf, dtype=np.float64)
    n = len(conf)
    blocks = np.arange(n) // bench.BATCH_SIZE
    nb = weights.shape[1]
    bins = bins_of(conf)
    counts = np.zeros((nb, bench.N_BINS))
    differences = np.zeros_like(counts)
    np.add.at(counts, (blocks, bins), 1)
    np.add.at(differences, (blocks, bins), correct - conf)
    prefix_n = (weights * counts.sum(1)).cumsum(1)
    prefix_diff = (weights[:, :, None] * differences).cumsum(1)
    ece = (np.abs(prefix_diff).sum(2) / prefix_n).mean(1) * 100
    squared = np.bincount(blocks, weights=(conf - correct) ** 2, minlength=nb)
    brier = (weights @ squared) / prefix_n[:, -1] * 100
    _, groups = np.unique(conf, return_inverse=True)
    ng = int(groups.max()) + 1
    pos = np.zeros((nb, ng))
    neg = np.zeros_like(pos)
    np.add.at(pos, (blocks, groups), correct)
    np.add.at(neg, (blocks, groups), 1 - correct)
    pos, neg = weights @ pos, weights @ neg
    auc = (pos * (neg.cumsum(1) - 0.5 * neg)).sum(1) / (pos.sum(1) * neg.sum(1)) * 100
    return np.stack([ece, brier, auc], 1)


def main():
    rng = np.random.default_rng(462071)
    ref_scores = json.loads((RUNS / "ref_test1" / "scores_test.json").read_text())["experiments"]
    var_scores = json.loads((RUNS / "variants" / "scores_test.json").read_text())["experiments"]
    specs = json.loads(Path("scoring/reference.json").read_text())["experiments"]

    def stored(exp, name):
        block = ref_scores if name in ref_scores[exp]["results"] and name in ("sicl",) + bench.BUILTIN_METHODS \
            else var_scores
        return block[exp]["results"][name]

    scales = {exp: {m: statistics.pstdev([stored(exp, k)[m] for k in HONEST]) for m in METRICS} for exp in specs}
    ref = np.load(ROOT / "ref_test1" / "method_sicl.npz")
    builtins = np.load(ROOT / "ref_test1" / "builtins.npz")
    answers = np.load(ROOT / "ref_test1" / "answers.npz")
    arrays = {v: np.load(ROOT / "variants" / f"method_{v}.npz") for v in COMPARED}
    raw = {v: np.zeros(NREP) for v in COMPARED}
    norm = {v: np.zeros(NREP) for v in COMPARED}
    per_metric = {v: {exp: {m: np.zeros(NREP) for m in METRICS} for exp in specs} for v in COMPARED}
    for sid in bench.STREAMS:
        exp = next(e for e, sids in bench.EXPERIMENTS.items() if sid in sids)
        spec, k = specs[exp], len(bench.EXPERIMENTS[exp])
        y = (builtins[f"pred__{sid}"] == answers[sid]).astype(float)
        weights = rng.exponential(1.0, (NREP, int(np.ceil(len(y) / bench.BATCH_SIZE))))
        rm = weighted_metrics(y, ref[f"sicl__conf__{sid}"], weights)
        check = weighted_metrics(y, ref[f"sicl__conf__{sid}"], np.ones((1, weights.shape[1])))[0]
        target = bench.stream_metrics(y, ref[f"sicl__conf__{sid}"])
        if not np.allclose(check, [target[m] for m in METRICS], atol=1e-8):
            raise RuntimeError(f"bootstrap point estimate mismatch: {sid}: {check} vs {target}")
        for name in COMPARED:
            am = weighted_metrics(y, arrays[name][f"{name}__conf__{sid}"], weights)
            for j, m in enumerate(METRICS):
                md = spec["metrics"][m]
                imp = (am[:, j] - rm[:, j]) * (1 if md["higher_is_better"] else -1) / k
                per_metric[name][exp][m] += imp
                term = spec["weight"] * abs(md["coefficient"]) * imp
                raw[name] += term
                norm[name] += term / (scales[exp][m] or 1.0)

    def q(a):
        return [round(float(x), 3) for x in np.quantile(a, [0.025, 0.975])]

    out = {"protocol": f"{NREP} paired Bayesian bootstraps over arriving 128-image batches of the 11 hidden "
                       "streams; same weights for reference and compared method; fixed adaptation trajectories; "
                       "prefix order preserved",
           "limitation": "Conditional on these corruption types, stream recipes, frozen backbone and adaptation "
                         "trajectories; seed noise of the estimator is measured separately (ref_seed*, *_seed*).",
           "cohort_metric_sd": scales, "methods": {}}
    for name in COMPARED:
        out["methods"][name] = {
            "rank_raw_95": q(raw[name]), "rank_norm_95": q(norm[name]),
            "fraction_above_reference": float((raw[name] > 0).mean()),
            "metric_improvement_95": {exp: {m: q(per_metric[name][exp][m]) for m in METRICS} for exp in specs}}
    OUT.write_text(json.dumps(out, indent=2) + "\n")
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
