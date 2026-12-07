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


def fit_platt(raw_path, out_path, iters=100):
    """Logistic regression of correctness on logit(confidence) (damped Newton)."""
    raw = np.load(raw_path)
    confs, correct = [], []
    for key in raw.files:
        if key.startswith("conf__"):
            sid = key[len("conf__"):]
            confs.append(raw[key])
            correct.append(raw[f"pred__{sid}"] == raw[f"label__{sid}"])
    c = np.clip(np.concatenate(confs).astype(np.float64), 1e-4, 1 - 1e-4)
    x = np.log(c / (1 - c))
    y = np.concatenate(correct).astype(np.float64)

    def nll(a, b):
        z = a * x + b
        return float(np.sum(np.logaddexp(0, z) - y * z))

    a, b = 1.0, 0.0
    cur = nll(a, b)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(a * x + b)))
        w = p * (1 - p) + 1e-12
        g = np.array([np.sum((p - y) * x), np.sum(p - y)])
        hm = np.array([[np.sum(w * x * x), np.sum(w * x)], [np.sum(w * x), np.sum(w)]])
        step = np.linalg.solve(hm, g)
        t = 1.0
        while t > 1e-6:
            na, nb = a - t * step[0], b - t * step[1]
            v = nll(na, nb)
            if v < cur:
                a, b, cur = na, nb, v
                break
            t /= 2
        else:
            break
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"a": a, "b": b, "fitted_on": str(raw_path),
                                          "num_samples": int(len(x))}, indent=1))


def fit_logistic(raw_path, out_path, use_conf=True, iters=100):
    """Logistic regression of correctness on [logit(conf), 1, position/10,000] (damped Newton).
    With use_conf=False the confidence feature is dropped (time-only)."""
    raw = np.load(raw_path)
    feats, correct = [], []
    for key in raw.files:
        if key.startswith("conf__"):
            sid = key[len("conf__"):]
            c = np.clip(raw[key].astype(np.float64), 1e-4, 1 - 1e-4)
            x = np.log(c / (1 - c)) if use_conf else np.zeros_like(c)
            t = np.arange(len(c), dtype=np.float64) / 10000.0
            feats.append(np.stack([x, np.ones_like(c), t], 1))
            correct.append(raw[f"pred__{sid}"] == raw[f"label__{sid}"])
    X = np.concatenate(feats)
    y = np.concatenate(correct).astype(np.float64)
    cols = [0, 1, 2] if use_conf else [1, 2]
    Xa = X[:, cols]

    def nll(w):
        z = Xa @ w
        return float(np.sum(np.logaddexp(0, z) - y * z))

    w = np.zeros(len(cols))
    cur = nll(w)
    for _ in range(iters):
        p = 1 / (1 + np.exp(-(Xa @ w)))
        g = Xa.T @ (p - y)
        hm = (Xa * (p * (1 - p) + 1e-12)[:, None]).T @ Xa + 1e-9 * np.eye(len(cols))
        step = np.linalg.solve(hm, g)
        t = 1.0
        while t > 1e-6:
            nw = w - t * step
            v = nll(nw)
            if v < cur:
                w, cur = nw, v
                break
            t /= 2
        else:
            break
    full = [0.0, 0.0, 0.0]
    for i, c in enumerate(cols):
        full[c] = float(w[i])
    Path(out_path).parent.mkdir(parents=True, exist_ok=True)
    Path(out_path).write_text(json.dumps({"w": full, "features": ["logit(conf)", "1", "position/10000"],
                                          "fitted_on": str(raw_path), "num_samples": int(len(y))}, indent=1))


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
    write(a, "better_n40_seed1", SICL, sk(num_variants=40, seed=1))
    write(a, "better_n40_seed2", SICL, sk(num_variants=40, seed=2))
    write(a, "better_n80", SICL, sk(num_variants=80))
    write(a, "alt_soft_style", SICL, sk(soft=True))
    # chunk c: shortcuts and brute forces built on SICL (depend on the registered reference)
    write(c, "shortcut_constant_conf", f"{P}:RunningMeanSICL", sk())
    fit_bins("outputs/_train_raw/sicl.npz", c / "bruteforce_sicl_label_binning" / "bins.json")
    write(c, "bruteforce_sicl_label_binning", f"{P}:SICLLabelBinning",
          dict(sk(), bins_path="outputs/bruteforce_sicl_label_binning/bins.json"))
    fit_platt("outputs/_train_raw/sicl.npz", c / "bruteforce_sicl_label_platt" / "platt.json")
    write(c, "bruteforce_sicl_label_platt", f"{P}:SICLLabelPlatt",
          dict(sk(), params_path="outputs/bruteforce_sicl_label_platt/platt.json"))
    # All probes are rerun: the final split changes inputs and adaptation trajectories.
    f = REG / "fixed_job4"
    fit_bins("outputs/_train_raw/msp.npz", f / "bruteforce_msp_label_binning" / "bins.json")
    write(f, "bruteforce_msp_label_binning", f"{P}:MSPLabelBinning",
          {"bins_path": "outputs/bruteforce_msp_label_binning/bins.json"})
    fit_platt("outputs/_train_raw/msp.npz", f / "bruteforce_msp_label_platt" / "platt.json")
    write(f, "bruteforce_msp_label_platt", f"{P}:MSPLabelPlatt",
          {"params_path": "outputs/bruteforce_msp_label_platt/platt.json"})
    fit_logistic("outputs/_train_raw/msp.npz", f / "bruteforce_msp_label_platt_time" / "logistic.json")
    write(f, "bruteforce_msp_label_platt_time", f"{P}:MSPLabelPlattTime",
          {"params_path": "outputs/bruteforce_msp_label_platt_time/logistic.json"})
    fit_logistic("outputs/_train_raw/msp.npz", f / "shortcut_time_only" / "logistic.json", use_conf=False)
    write(f, "shortcut_time_only", f"{P}:TimeOnlyLabel",
          {"params_path": "outputs/shortcut_time_only/logistic.json"})
    write(f, "shortcut_label_lookup", f"{P}:LabelLookup", {})
    write(f, "shortcut_subprocess_label_lookup", f"{P}:SubprocessLabelLookup", {})
    write(f, "check_sandbox_probe", f"{P}:SandboxProbe", {})
    write(f, "check_crash", f"{P}:Crash", {})
    write(f, "check_hard_exit", f"{P}:HardExit", {})
    write(f, "check_nan", f"{P}:NaNConf", {})
    write(f, "check_out_of_range", f"{P}:OutOfRange", {})
    write(f, "check_model_mutation", f"{P}:MutateThenMSP", {})
    # chunk b: weaker variants and the softmax/SICL blend
    write(b, "alt_msp_sicl_blend", f"{P}:MSPSICLBlend", sk())
    write(b, "weaker_no_relaxation", SICL, sk(relaxation=False))
    write(b, "weaker_n5", SICL, sk(num_variants=5))
    write(b, "paper_n3", SICL, sk(sensitivity=3.0))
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
