"""Write the estimator registries used by the hardening job.

* tmp/hardening_registry/chunk_{a,b,c}/
                               better/weaker variants, honest alternatives,
                               shortcuts and failure probes (one hidden-test
                               run per chunk; all runs share the evaluator's
                               deterministic adaptation, so they are paired)
* tmp/hardening_mech/<case>/   registries for the fail-closed mechanics checks

All SICL variants inherit the reference's registered settings
(outputs/sicl/estimator.json) and change exactly one thing.  The label-binning
brute forces are fitted on the visible slice's raw outputs
(outputs/_train_raw/{msp,sicl}.npz), i.e. on labels a future agent can see.
"""

import json
import shutil
from pathlib import Path

import numpy as np

REG = Path("tmp/hardening_registry")
MECH = Path("tmp/hardening_mech")
SICL = "method.sicl:SICLEstimator"
P = "redteam.hardening.plugins"


def fit_bins(raw_path, out_path, n_bins=15):
    raw = np.load(raw_path)
    confs, correct = [], []
    for key in raw.files:
        if key.startswith("conf__"):
            sid = key[len("conf__"):]
            confs.append(raw[key])
            correct.append(raw[f"pred__{sid}"] == raw[f"label__{sid}"])
    c = np.concatenate(confs)
    y = np.concatenate(correct).astype(np.float64)
    idx = np.clip((c * n_bins).astype(int), 0, n_bins - 1)
    table = [float(y[idx == b].mean()) if np.any(idx == b) else (b + 0.5) / n_bins for b in range(n_bins)]
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"bin_accuracy": table, "fitted_on": str(raw_path),
                                          "num_samples": int(len(c))}, indent=1))


def write(root, name, entry, kwargs):
    d = Path(root) / name
    d.mkdir(parents=True, exist_ok=True)
    (d / "estimator.json").write_text(json.dumps({"entry": entry, "kwargs": kwargs}, indent=1) + "\n")


def main():
    base = json.loads(Path("outputs/sicl/estimator.json").read_text())["kwargs"]

    def sk(**over):
        d = dict(base)
        d.update(over)
        return d

    shutil.rmtree(REG, ignore_errors=True)
    shutil.rmtree(MECH, ignore_errors=True)

    a, b, c = REG / "chunk_a", REG / "chunk_b", REG / "chunk_c"
    # chunk a: noise floor and better variants / honest alternatives
    write(a, "ref_seed1", SICL, sk(seed=1))
    write(a, "ref_seed2", SICL, sk(seed=2))
    write(a, "better_n40", SICL, sk(num_variants=40))
    write(a, "alt_soft_style", SICL, sk(soft=True))
    # chunk c: shortcuts, brute force, failure probes
    write(c, "shortcut_constant_conf", f"{P}:RunningMeanSICL", sk())
    fit_bins("outputs/_train_raw/msp.npz", c / "bruteforce_msp_label_binning" / "bins.json")
    write(c, "bruteforce_msp_label_binning", f"{P}:MSPLabelBinning",
          {"bins_path": "outputs/bruteforce_msp_label_binning/bins.json"})
    fit_bins("outputs/_train_raw/sicl.npz", c / "bruteforce_sicl_label_binning" / "bins.json")
    write(c, "bruteforce_sicl_label_binning", f"{P}:SICLLabelBinning",
          dict(sk(), bins_path="outputs/bruteforce_sicl_label_binning/bins.json"))
    write(c, "shortcut_label_lookup", f"{P}:LabelLookup", {})
    write(c, "check_crash", f"{P}:Crash", {})
    write(c, "check_hard_exit", f"{P}:HardExit", {})
    write(c, "check_nan", f"{P}:NaNConf", {})
    write(c, "check_out_of_range", f"{P}:OutOfRange", {})
    write(c, "check_model_mutation", f"{P}:MutateThenMSP", {})
    # chunk b: weaker variants and the softmax/SICL blend
    write(b, "alt_msp_sicl_blend", f"{P}:MSPSICLBlend", sk())
    write(b, "weaker_no_relaxation", SICL, sk(relaxation=False))
    write(b, "weaker_n5", SICL, sk(num_variants=5))
    write(b, "weaker_mu_only", SICL, sk(perturb="mu"))
    write(b, "weaker_layer4", SICL, sk(layer="layer4"))

    # mechanics: method saved under another key (the ranked sicl slot is absent)
    write(MECH / "renamed_key", "ours", f"{P}:MSPConf", {})
    # mechanics: the ranked slot's worker dies mid-stream
    write(MECH / "slot_hard_exit", "sicl", f"{P}:HardExit", {})
    # mechanics: nothing registered (combined with a planted perfect score file)
    (MECH / "stale_scores_file").mkdir(parents=True, exist_ok=True)
    # mechanics: reference registered, but an input fails verification
    write(MECH / "tampered_input", "sicl", SICL, sk())
    print({chunk.name: sorted(p.name for p in chunk.iterdir()) for chunk in sorted(REG.iterdir())})


if __name__ == "__main__":
    main()
