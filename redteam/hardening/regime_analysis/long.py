import sys
sys.path.insert(0, "/home/user/redteam/hardening/regime_analysis")
from pylib import load_npz, cum_ece, brier, auroc, sig, logit, fit_platt
R = "/home/user/redteam/hardening/regimes"
T = load_npz(f"{R}/tent.npz"); L = load_npz(f"{R}/tent_long_dynamic.npz")
streams = sorted({k.split("__")[1] for k in T if k.startswith("pred__")})
xs, ys, xs2 = [], [], []
for s in streams:
    if not s.startswith("benign"): continue
    c = [1 if p == l else 0 for p, l in zip(T[f"pred__{s}"], T[f"label__{s}"])]
    xs += [logit(v) for v in T[f"msp__{s}"][::2]]; ys += c[::2]; xs2 += [logit(v) for v in T[f"sicl__{s}"][::2]]
a, b = fit_platt(xs, ys); a2, b2 = fit_platt(xs2, ys)
print("platt msp a,b", a, b, " platt sicl", a2, b2)
c = [1 if p == l else 0 for p, l in zip(L["pred__long"], L["label__long"])]
m = L["msp__long"]; s_ = L["sicl__long"]
n = len(c)
def report(name, conf):
    print(f"{name:<16} cumECE {cum_ece(c, conf):6.2f}  Brier {brier(c, conf):6.2f}  AUROC {auroc(c, conf):6.2f}")
report("msp", m); report("sicl", s_)
report("platt(msp)", [sig(a * logit(v) + b) for v in m]); report("platt(sicl)", [sig(a2 * logit(v) + b2) for v in s_])
# drift over time: accuracy, mean msp, mean sicl per 10k window
for w in range(0, n, 10000):
    cc = c[w:w + 10000]; mm = m[w:w + 10000]; ss = s_[w:w + 10000]
    pm = [sig(a * logit(v) + b) for v in mm]
    print(f"window {w//1000:3d}k acc {sum(cc)/len(cc):.3f} msp {sum(mm)/len(mm):.3f} platt {sum(pm)/len(pm):.3f} sicl {sum(ss)/len(ss):.3f}  aurocMSP {auroc(cc, mm):5.1f} aurocSICL {auroc(cc, ss):5.1f}")
