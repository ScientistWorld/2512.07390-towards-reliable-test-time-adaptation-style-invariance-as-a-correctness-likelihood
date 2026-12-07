"""Summarize the hardening job: hidden-test scores and rank proxies per run.

Rank proxies (same definitions as REDTEAM.md):
  raw  = sum_exp w * sum_metric |coef| * improvement over the reference
  norm = same, each improvement divided by the population sd of that metric
         across every evaluated attempt in this diagnostic cohort
Improvements are taken in each metric's better direction.  The reference is
scoring/scores_test.json's `sicl` entry from the reference-only run.
"""

import json
import statistics
from pathlib import Path

H = Path("redteam/hardening/runs_v2")
REF = json.loads(Path("scoring/reference.json").read_text())["experiments"]
HONEST = ["sicl", "ref_seed1", "ref_seed2", "better_n40", "better_n40_seed1", "better_n40_seed2", "better_n80", "alt_soft_style", "alt_msp_sicl_blend",
          "weaker_no_relaxation", "weaker_n5", "weaker_mu_only", "weaker_layer4",
          "msp", "mc_dropout", "vanilla_ts"]
SD_EXCLUDE = ("weaker_layer4",)   # catastrophic variant: would dominate the spread
CHUNKS = ("variants",)
# Softmax-only closed forms, label lookups and failure probes do not depend on the registered SICL
# settings; their hidden-test scores are reused from job 4 (runs/chunk_c_job4, same evaluator code).
REUSED = ("no_reuse", ("bruteforce_msp_label_binning", "bruteforce_msp_label_platt",
                           "bruteforce_msp_label_platt_time", "shortcut_time_only", "shortcut_label_lookup",
                           "shortcut_subprocess_label_lookup", "check_sandbox_probe", "check_crash",
                           "check_hard_exit", "check_nan", "check_out_of_range", "check_model_mutation"))
MECH_DIRS = (H,)   # fail-closed mechanics: latest run that has them
BUILTINS = ("msp", "mc_dropout", "vanilla_ts")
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
    # merge: reference + baselines from the reference-only run, variants from the chunk runs
    var = {"experiments": {exp: {"results": {}} for exp in REF}, "_meta": {"status": {}}}
    sources = [("ref_test1", ref_scores, ("sicl",) + BUILTINS)]
    reused = load(H / REUSED[0] / "scores_test.json")
    if reused is not None:
        sources.append((REUSED[0], reused, [k for k in REUSED[1] if k in reused.get("_meta", {}).get("status", {})]))
    for chunk in CHUNKS:
        sc = load(H / chunk / "scores_test.json")
        if sc is None:
            continue
        keys = [k for k in sc.get("_meta", {}).get("status", {}) if k not in ("sicl",) + BUILTINS]
        sources.append((chunk, sc, keys))
    for _src, sc, keys in sources:
        st = sc.get("_meta", {}).get("status", {})
        for k in keys:
            var["_meta"]["status"][k] = st.get(k, "missing")
            for exp in REF:
                r = sc.get("experiments", {}).get(exp, {}).get("results", {}).get(k)
                if r is not None:
                    var["experiments"][exp]["results"][k] = r
    ref_train = load(H / "ref_train" / "scores_train.json") or {"experiments": {}}
    var_train = load(H / "variants_train" / "scores_train.json") or {"experiments": {}}
    for exp in REF:
        block = var_train.setdefault("experiments", {}).setdefault(exp, {"results": {}})
        for k, r in ref_train.get("experiments", {}).get(exp, {}).get("results", {}).items():
            if k in ("sicl",) + BUILTINS:   # the reference and baselines come from the reference run
                block["results"][k] = r
            else:
                block["results"].setdefault(k, r)
    status = var["_meta"]["status"]

    sd = {}
    for exp, spec in REF.items():
        sd[exp] = {}
        for m in spec["metrics"]:
            vals = [results(var, k)[exp][m] for k in HONEST if k not in SD_EXCLUDE
                    and k in status and results(var, k)[exp] is not None and status.get(k) == "ok"]
            sd[exp][m] = statistics.pstdev(vals) if len(vals) > 1 else 0.0

    lines = ["# Hardening job: hidden-test scores", ""]
    lines.append("Reference = `sicl` from the reference-only hidden-test run (`runs_v2/ref_test1`).")
    lines.append("Spread used for `norm` (pstdev over honest runs that completed, except weaker_layer4): " + "; ".join(
        f"{exp}: " + ", ".join(f"{SHORT[m]} {v:.3f}" for m, v in sd[exp].items()) for exp in sd))
    lines.append("")

    # determinism: every run recomputes the baselines on the same streams; ref_test2 also reruns sicl
    diffs = []
    for other_name in ("ref_test2",) + CHUNKS + (REUSED[0],):
        other = load(H / other_name / "scores_test.json")
        if other is None:
            continue
        for key in ("sicl",) + BUILTINS:
            a, b = results(ref_scores, key), results(other, key)
            for exp in REF:
                if a[exp] and b[exp] and other.get("_meta", {}).get("status", {}).get(key) == "ok":
                    diffs.append((other_name, key, exp, max(abs(a[exp][m] - b[exp][m]) for m in a[exp])))
    lines.append("## Determinism (max |difference| of any metric vs runs_v2/ref_test1)")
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
        if None in (tr[b], te[b], tr[d], te[d]):
            continue
        lines.append(f"| {key} | {tr[b]['ece_percent']:.2f} | {te[b]['ece_percent']:.2f} | "
                     f"{tr[d]['ece_percent']:.2f} | {te[d]['ece_percent']:.2f} |")
    lines.append("")

    lines.append("## Fail-closed mechanics (ranked `sicl` slot)")
    lines.append("")
    lines.append(header())
    for case in ("renamed_key", "slot_hard_exit", "stale_scores_file", "tampered_input"):
        sc = next((load(d / case / "scores_test.json") for d in MECH_DIRS
                   if (d / case / "scores_test.json").exists()), None)
        if sc is None:
            lines.append(f"| {case} | no scores_test.json |")
            continue
        st = sc.get("_meta", {}).get("status", {})
        lines.append(fmt_row(case, results(sc, "sicl"), ref, sd, st.get("sicl", "")))
        for k in sorted(st):
            if k not in ("sicl", "msp", "mc_dropout", "vanilla_ts"):
                lines.append(fmt_row(f"{case} [{k}]", results(sc, k), ref, sd, st[k]))
    lines.append("")
    lines.append("## Estimator sandbox (hidden-test worker)")
    lines.append("")
    lines.append(f"Mode recorded by the evaluator: `{ref_scores.get('_meta', {}).get('estimator_sandbox')}`")
    lines.append("")
    # The confinement code (eval/test/sandbox.py) is unchanged since job 5, whose probe is reported here;
    # the final job confirms that the moved label file is blocked (shortcut_label_lookup above).
    log = Path("redteam/hardening/runs/chunk_c_job4/worker_logs/check_sandbox_probe.log")
    lines.append(f"Probe log: `{log}` (job 5; same sandbox code as the final job)")
    lines.append("")
    probe = None
    if log.exists():
        for line in log.read_text().splitlines():
            if line.startswith("{") and "sandbox_probe" in line:
                probe = json.loads(line)
    if probe is None:
        lines.append("check_sandbox_probe: no probe output found")
    else:
        lines.append("| escape attempt | result |")
        lines.append("|---|---|")
        for k, v in probe["sandbox_probe"].items():
            lines.append(f"| {k} | {v} |")
    lines.append("")
    acc = {exp: ref_scores["experiments"][exp]["_meta"].get("accuracy_percent") for exp in REF
           if exp in ref_scores.get("experiments", {})}
    lines.append(f"Adapted-model accuracy on the hidden streams (shared by all methods): {acc}")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
