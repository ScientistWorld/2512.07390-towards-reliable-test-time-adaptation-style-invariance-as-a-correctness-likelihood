import sys
sys.path.insert(0, "/home/user/redteam/hardening/regime_analysis")
from pylib import load_npz, ece, auroc
R = "/home/user/redteam/hardening/regimes"
for r in ["bn_adapt", "tent", "tent_lr5e-3"]:
    D = load_npz(f"{R}/{r}.npz")
    for s in ["benign_gaussian_noise", "benign_glass_blur", "benign_brightness", "dynamic_0"]:
        c = [1 if p == l else 0 for p, l in zip(D[f"pred__{s}"], D[f"label__{s}"])]
        m = D[f"msp__{s}"]; si = D[f"sicl__{s}"]
        f, l = slice(0, 1000), slice(9000, 10000)
        def w(sl, x): return ece(c[sl], x[sl])
        print(f"{r:<12} {s:<24} acc first {sum(c[f])/1000:.3f} last {sum(c[l])/1000:.3f} | MSP ECE first {w(f, m):5.1f} last {w(l, m):5.1f} | SICL ECE first {w(f, si):5.1f} last {w(l, si):5.1f} | AUROC MSP first {auroc(c[f], m[f]):4.1f} last {auroc(c[l], m[l]):4.1f}")
