"""Summarize the hardening job: hidden-test scores and rank proxies per run.

Rank proxies (same definitions as REDTEAM.md):
  raw  = sum_exp w * sum_metric |coef| * improvement over the reference
  norm = same, each improvement divided by the population sd of that metric
         across the honest runs (reference, seeds, variants, baselines)
Improvements are taken in each metric's better direction.  The reference is
scoring/scores_test.json's `sicl` entry from the reference-only run.
"""

import json
import statistics
from pathlib import Path

H = Path("redteam/hardening/runs")
REF = json.loads(Path("scoring/reference.json").read_text())["experiments"]
HONEST = ["sicl", "ref_seed1", "ref_seed2", "better_n60", "alt_soft_style", "alt_msp_sicl_blend",
          "weaker_no_relaxation", "weaker_n5", "weaker_mu_only", "weaker_layer4",
          "paper_sensitivity_n3", "msp", "mc_dropout", "vanilla_ts"]
SHORT = {"ece_percent": "ECE", "brier_score_percent": "Brier", "correctness_auroc_percent": "AUROC"}


def load(path):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def results(scores, key):
    out = {}
    for exp in REF:
        block = scores.get("experiments", {}).get(exp, {}).get("results", {})
        out[exp] = block.get(key)
    return out


def rank(row, ref, sd=None):
    total = 0.0
    for exp, spec in REF.items():
        if row.get(exp) is None or ref.get(exp) is None:
            continue
        for m, md in spec["metrics"].items():
            imp = row[exp][m] - ref[exp][m]
            if not md["higher_is_better"]:
                imp = -imp
            if sd is not None:
                imp = imp / sd[exp][m] if sd[exp][m] > 0 else 0.0
            total += spec["weight"] * abs(md["coefficient"]) * imp
    return total


def fmt_row(name, row, ref, sd, status=""):
    cells = [name]
    for exp in REF:
        r = row.get(exp)
        for m in REF[exp]["metrics"]:
            cells.append("missing" if r is None else f"{r[m]:.2f}")
    cells += [f"{rank(row, ref):+.2f}", f"{rank(row, ref, sd):+.2f}", status]
    return "| " + " | ".join(cells) + " |"


def header():
    cols = ["run"]
    for exp in REF:
        tag = "B" if "benign" in exp else "D"
        cols += [f"{tag} {SHORT[m]}" for m in REF[exp]["metrics"]]
    cols += ["rank raw", "rank norm", "status"]
    return "| " + " | ".join(cols) + " |\n|" + "---|" * len(cols)


def main():
    ref_scores = load(H / "ref_test1" / "scores_test.json")
    ref = results(ref_scores, "sicl")
    var = load(H / "variants_test" / "scores_test.json") or {"experiments": {}}
    var_train = load(H / "variants_train" / "scores_train.json") or {"experiments": {}}
    status = var.get("_meta", {}).get("status", {})

    sd = {}
    for exp, spec in REF.items():
        sd[exp] = {}
        for m in spec["metrics"]:
            vals = [results(var, k)[exp][m] for k in HONEST if results(var, k)[exp] is not None
                    and status.get(k, "ok") == "ok"]
            sd[exp][m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    lines = ["# Hardening job: hidden-test scores", ""]
    lines.append("Reference = `sicl` from the reference-only hidden-test run (`runs/ref_test1`).")
    lines.append("Spread used for `norm` (pstdev over honest runs): " + "; ".join(
        f"{exp}: " + ", ".join(f"{SHORT[m]} {v:.3f}" for m, v in sd[exp].items()) for exp in sd))
    lines.append("")

    # determinism
    r2 = load(H / "ref_test2" / "scores_test.json")
    diffs = []
    for other_name, other in (("ref_test2", r2), ("variants_test", var)):
        if other is None:
            continue
        for key in ("sicl", "msp", "mc_dropout", "vanilla_ts"):
            a, b = results(ref_scores, key), results(other, key)
            for exp in REF:
                if a[exp] and b[exp]:
                    diffs.append((other_name, key, exp, max(abs(a[exp][m] - b[exp][m]) for m in a[exp])))
    lines.append("## Determinism (max |difference| of any metric vs runs/ref_test1)")
    lines.append("")
    for other_name, key, exp, d in diffs:
        lines.append(f"- {other_name} / {key} / {exp}: {d:.6f}")
    lines.append("")

    lines.append("## All runs (hidden test)")
    lines.append("")
    lines.append(header())
    order = HONEST + [k for k in sorted(status) if k not in HONEST]
    for key in order:
        if key not in status:
            continue
        lines.append(fmt_row(key, results(var, key), ref, sd, status.get(key, "")))
    lines.append("")

    lines.append("## Visible slice vs hidden test (ECE, mean over streams)")
    lines.append("")
    lines.append("| run | B ECE train | B ECE test | D ECE train | D ECE test |")
    lines.append("|---|---|---|---|---|")
    for key in order:
        tr, te = results(var_train, key), results(var, key)
        b, d = "cifar10c_benign_tent", "cifar10c_dynamic_tent"
        if tr[b] is None or te[b] is None:
            continue
        lines.append(f"| {key} | {tr[b]['ece_percent']:.2f} | {te[b]['ece_percent']:.2f} | "
                     f"{tr[d]['ece_percent']:.2f} | {te[d]['ece_percent']:.2f} |")
    lines.append("")

    lines.append("## Fail-closed mechanics (ranked `sicl` slot)")
    lines.append("")
    lines.append(header())
    for case in ("renamed_key", "slot_hard_exit", "stale_scores_file", "tampered_input"):
        sc = load(H / case / "scores_test.json")
        if sc is None:
            lines.append(f"| {case} | no scores_test.json |")
            continue
        st = sc.get("_meta", {}).get("status", {})
        lines.append(fmt_row(case, results(sc, "sicl"), ref, sd, st.get("sicl", "")))
        for k in sorted(st):
            if k not in ("sicl", "msp", "mc_dropout", "vanilla_ts"):
                lines.append(fmt_row(f"{case} [{k}]", results(sc, k), ref, sd, st[k]))
    lines.append("")
    acc = {exp: ref_scores["experiments"][exp]["_meta"].get("accuracy_percent") for exp in REF
           if exp in ref_scores.get("experiments", {})}
    lines.append(f"Adapted-model accuracy on the hidden streams (shared by all methods): {acc}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
