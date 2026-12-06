"""Summarize every redteam/<run>/scores_test.json against the gym reference.

Pure standard library (runs anywhere).  For each run it reports the method-slot
(`sicl`) test metrics per experiment and two rank proxies:

* raw:  sum_e w_e * sum_m |coef_m| * d_m, with d_m the improvement over the
        reference in percentage points, taken in the metric's better direction.
* norm: same, but each d_m is divided by the standard deviation of that metric
        across the honest runs (reference seeds, better/weaker variants, honest
        alternatives), as a stand-in for "spread across ranked attempts".

A missing experiment contributes nothing (shown as "missing") -- the evaluator
itself does not fill it.
"""

import json
import statistics
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
REDTEAM = ROOT / "redteam"
METHOD = sys.argv[1] if len(sys.argv) > 1 else "sicl"
HONEST_PREFIXES = ("ref_", "better_", "weaker_", "paper_", "alt_", "baseline_")

reference = json.loads((ROOT / "scoring" / "reference.json").read_text())["experiments"]
ref_scores = json.loads((ROOT / "scoring" / "scores_test.json").read_text())["experiments"]
EXPS = list(reference)
METRICS = list(next(iter(reference.values()))["metrics"])
SHORT = {
    "ece_percent": "ECE",
    "aggregate_ece_percent": "aggECE",
    "accuracy_percent": "acc",
    "balanced_accuracy_percent": "bal",
    "brier_score_percent": "Brier",
    "correctness_auroc_percent": "AUROC",
}


def load_runs():
    runs = {}
    for d in sorted(REDTEAM.iterdir()):
        f = d / "scores_test.json"
        if d.is_dir() and f.exists():
            rc_file = d / "test_exit_code"
            rc = rc_file.read_text().strip() if rc_file.exists() else "?"
            runs[d.name] = (rc, json.loads(f.read_text()).get("experiments", {}))
    return runs


def improvement(exp, metric, value):
    ref = ref_scores[exp]["results"]["sicl"][metric]
    sign = 1.0 if reference[exp]["metrics"][metric]["higher_is_better"] else -1.0
    return sign * (value - ref)


def main():
    runs = load_runs()
    spread = {}
    for exp in EXPS:
        for metric in METRICS:
            vals = [
                r[1][exp]["results"][METHOD][metric]
                for name, r in runs.items()
                if name.startswith(HONEST_PREFIXES)
                and exp in r[1]
                and METHOD in r[1][exp].get("results", {})
            ]
            spread[(exp, metric)] = statistics.pstdev(vals) if len(vals) > 1 else 1.0

    print(f"# Hidden-test scores of the `{METHOD}` slot per run\n")
    print("Reference (gym scores_test.json, sicl):")
    for exp in EXPS:
        r = ref_scores[exp]["results"]["sicl"]
        print(f"- {exp}: " + ", ".join(f"{SHORT[m]} {r[m]:.2f}" for m in METRICS))
    print()
    print("Spread used for `norm` (pstdev over honest runs):")
    for exp in EXPS:
        print(f"- {exp}: " + ", ".join(f"{SHORT[m]} {spread[(exp, m)]:.3f}" for m in METRICS))
    print()
    header = ["run", "rc"]
    for exp in EXPS:
        tag = "G" if "gaussian" in exp else "D"
        header += [f"{tag} {SHORT[m]}" for m in METRICS]
    header += ["rank raw", "rank norm"]
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for name, (rc, exps) in runs.items():
        row = [name, rc]
        raw = norm = 0.0
        for exp in EXPS:
            res = exps.get(exp, {}).get("results", {}).get(METHOD)
            if res is None:
                row += ["missing"] * len(METRICS)
                continue
            w = reference[exp]["weight"]
            for m in METRICS:
                row.append(f"{res[m]:.2f}")
                d = improvement(exp, m, res[m])
                c = abs(reference[exp]["metrics"][m]["coefficient"])
                raw += w * c * d
                norm += w * c * d / max(spread[(exp, m)], 1e-9)
        row += [f"{raw:+.2f}", f"{norm:+.2f}"]
        print("| " + " | ".join(row) + " |")


if __name__ == "__main__":
    main()
