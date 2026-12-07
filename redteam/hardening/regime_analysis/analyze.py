"""Pure-Python: SICL vs label-fitted Platt maps across adaptation regimes (visible slice)."""
import sys, math
sys.path.insert(0, "/home/user/redteam/hardening/regime_analysis")
from pylib import load_npz, cum_ece, brier, auroc, sig, logit
R = "/home/user/redteam/hardening/regimes"
from pylib import fit_platt as _fp
def fit_platt(x, y):
    return _fp(x, y)
regimes = sys.argv[1].split(",") if len(sys.argv) > 1 else ["tent", "bn_adapt", "tent_lr5e-3"]
D = {r: load_npz(f"{R}/{r}.npz") for r in ["tent", "bn_adapt", "tent_lr5e-3", "tent_lr2e-2"]}
streams = sorted({k.split("__")[1] for k in D["tent"] if k.startswith("pred__")})
def get(r, s, key):
    d = D[r]; c = [1 if p == l else 0 for p, l in zip(d[f"pred__{s}"], d[f"label__{s}"])]
    return c, d[f"{key}__{s}"]
SUB = 2
def train_set(regs, s, key):
    tr = [t for t in streams if t.startswith("benign") and t != s] if s.startswith("benign") else [t for t in streams if t.startswith("benign")]
    xs, ys = [], []
    for r in regs:
        for t in tr:
            c, p = get(r, t, key); xs += [logit(v) for v in p[::SUB]]; ys += c[::SUB]
    return xs, ys
def metr(c, p): return (cum_ece(c, p), brier(c, p), auroc(c, p))
for r in regimes:
    rows = {}
    for s in streams:
        c, m = get(r, s, "msp"); _, sc = get(r, s, "sicl")
        out = {"msp": metr(c, m), "sicl": metr(c, sc)}
        a, b = fit_platt(*train_set(["tent"], s, "msp")); out["platt_tent(msp)"] = metr(c, [sig(a * logit(v) + b) for v in m])
        a, b = fit_platt(*train_set([r], s, "msp")); out["platt_same(msp)"] = metr(c, [sig(a * logit(v) + b) for v in m])
        a, b = fit_platt(*train_set(["tent", "bn_adapt", "tent_lr5e-3"], s, "msp")); out["platt_pool3(msp)"] = metr(c, [sig(a * logit(v) + b) for v in m])
        for k, v in out.items(): rows.setdefault(k, []).append((s, v))
    print(f"=== regime {r}", flush=True)
    for k, v in rows.items():
        def mean(pref): 
            vs = [x for s, x in v if s.startswith(pref)]; return [sum(z[i] for z in vs) / len(vs) for i in range(3)]
        b, d = mean("benign"), mean("dynamic")
        print(f"  {k:<18} benign ECE {b[0]:6.2f} Brier {b[1]:6.2f} AUROC {b[2]:6.2f} | dynamic ECE {d[0]:6.2f} Brier {d[1]:6.2f} AUROC {d[2]:6.2f}", flush=True)
