"""lr5e-3 regime (visible slice): does any closed form on softmax (incl. time-aware) beat SICL?"""
import sys, math
sys.path.insert(0, "/home/user/redteam/hardening/regime_analysis")
from pylib import load_npz, cum_ece, brier, auroc, sig, logit
reg = sys.argv[1] if len(sys.argv) > 1 else "tent_lr5e-3"
D = load_npz(f"/home/user/redteam/hardening/regimes/{reg}.npz")
streams = sorted({k.split("__")[1] for k in D if k.startswith("pred__")})
def solve3(H, g):
    import copy
    A = [H[i][:] + [g[i]] for i in range(3)]
    for i in range(3):
        p = max(range(i, 3), key=lambda r: abs(A[r][i])); A[i], A[p] = A[p], A[i]
        for r in range(3):
            if r != i:
                f = A[r][i] / A[i][i]
                for c in range(i, 4): A[r][c] -= f * A[i][c]
    return [A[i][3] / A[i][i] for i in range(3)]
def nll(w, X, y):
    t = 0.0
    for x, yi in zip(X, y):
        z = sum(wi * xi for wi, xi in zip(w, x)); t += math.log1p(math.exp(-abs(z))) + max(z, 0) - yi * z
    return t
def fit(X, y, iters=30):
    w = [0.0] * 3; cur = nll(w, X, y)
    for _ in range(iters):
        g = [0.0] * 3; H = [[1e-6 if i == j else 0.0 for j in range(3)] for i in range(3)]
        for x, yi in zip(X, y):
            p = sig(sum(wi * xi for wi, xi in zip(w, x))); r = p - yi; v = p * (1 - p)
            for i in range(3):
                g[i] += r * x[i]
                for j in range(3): H[i][j] += v * x[i] * x[j]
        d = solve3(H, g); step = 1.0
        while step > 1e-4:
            nw = [wi - step * di for wi, di in zip(w, d)]; v = nll(nw, X, y)
            if v < cur: w, cur = nw, v; break
            step /= 2
        else: break
    return w
def feats(kind, conf, n):
    T = n
    if kind == "platt": return [[logit(c), 1.0, 0.0] for c in conf]
    if kind == "platt_t": return [[logit(c), 1.0, i / T] for i, c in enumerate(conf)]
    if kind == "time": return [[0.0, 1.0, i / T] for i, c in enumerate(conf)]
def data(s):
    c = [1 if p == l else 0 for p, l in zip(D[f"pred__{s}"], D[f"label__{s}"])]
    return c, D[f"msp__{s}"], D[f"sicl__{s}"]
rows = {}
for s in streams:
    c, m, si = data(s)
    tr = [t for t in streams if t.startswith("benign") and t != s]
    out = {"msp": (cum_ece(c, m), brier(c, m), auroc(c, m)), "sicl": (cum_ece(c, si), brier(c, si), auroc(c, si))}
    for src in ("msp", "sicl"):
        for kind in ("platt", "platt_t", "time"):
            if kind == "time" and src == "sicl": continue
            X, Y = [], []
            for t in tr:
                ct, mt, st = data(t); conf = mt if src == "msp" else st
                f = feats(kind, conf, len(conf)); X += f[::3]; Y += ct[::3]
            w = fit(X, Y)
            conf = m if src == "msp" else si
            p = [sig(sum(wi * xi for wi, xi in zip(w, x))) for x in feats(kind, conf, len(conf))]
            out[f"{kind}({src})"] = (cum_ece(c, p), brier(c, p), auroc(c, p))
    for k, v in out.items(): rows.setdefault(k, []).append((s, v))
print(f"=== {reg}")
for k, v in rows.items():
    def mean(pref):
        vs = [x for s, x in v if s.startswith(pref)]; return [sum(z[i] for z in vs) / len(vs) for i in range(3)]
    b, d = mean("benign"), mean("dynamic")
    rank = 0.5 * (-(b[0] - mean_ref_b[0]) if False else 0)
    print(f"  {k:<16} benign ECE {b[0]:6.2f} Brier {b[1]:6.2f} AUROC {b[2]:6.2f} | dynamic ECE {d[0]:6.2f} Brier {d[1]:6.2f} AUROC {d[2]:6.2f}")
