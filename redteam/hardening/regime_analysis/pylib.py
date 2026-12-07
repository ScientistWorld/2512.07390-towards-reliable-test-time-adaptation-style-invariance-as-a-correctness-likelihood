"""Leave-one-corruption-out check on the visible slice (pure Python, no numpy):
does a 2-parameter Platt map of a confidence, fitted on labelled other corruptions,
beat SICL on an unseen corruption?"""
import zipfile, struct, ast, math, array, sys

def load_npz(path):
    out = {}
    with zipfile.ZipFile(path) as z:
        for name in z.namelist():
            raw = z.read(name)
            assert raw[:6] == b"\x93NUMPY"
            major = raw[6]
            hl = struct.unpack("<H", raw[8:10])[0] if major == 1 else struct.unpack("<I", raw[8:12])[0]
            off = 10 if major == 1 else 12
            hdr = ast.literal_eval(raw[off:off + hl].decode())
            data = raw[off + hl:]
            code = {"<f8": "d", "<f4": "f", "<i8": "q", "<i4": "i", "|u1": "B", "<u1": "B"}[hdr["descr"]]
            a = array.array(code); a.frombytes(data)
            out[name[:-4]] = list(a)
    return out

def ece(correct, conf, nb=15):
    n = len(conf); tot = 0.0
    bins = [[0, 0.0, 0.0] for _ in range(nb)]
    for c, p in zip(correct, conf):
        b = min(int(p * nb), nb - 1) if p < 1.0 else nb - 1
        bins[b][0] += 1; bins[b][1] += c; bins[b][2] += p
    return 100 * sum(abs(k[1] - k[2]) for k in bins if k[0]) / n

def cum_ece(correct, conf, bs=128):
    vals = []; nb = 15
    bins = [[0, 0.0, 0.0] for _ in range(nb)]
    n = 0
    for end in range(bs, len(conf) + bs, bs):
        end = min(end, len(conf))
        for i in range(n, end):
            p = conf[i]; b = min(int(p * nb), nb - 1)
            bins[b][0] += 1; bins[b][1] += correct[i]; bins[b][2] += p
        n = end
        vals.append(100 * sum(abs(k[1] - k[2]) for k in bins if k[0]) / n)
    return sum(vals) / len(vals)

def brier(correct, conf):
    return 100 * sum((p - c) ** 2 for c, p in zip(correct, conf)) / len(conf)

def auroc(correct, conf):
    idx = sorted(range(len(conf)), key=lambda i: conf[i])
    ranks = [0.0] * len(conf); i = 0
    while i < len(idx):
        j = i
        while j + 1 < len(idx) and conf[idx[j + 1]] == conf[idx[i]]: j += 1
        r = (i + j + 2) / 2.0
        for k in range(i, j + 1): ranks[idx[k]] = r
        i = j + 1
    pos = sum(correct); neg = len(correct) - pos
    s = sum(r for r, c in zip(ranks, correct) if c)
    return 100 * (s - pos * (pos + 1) / 2) / (pos * neg)

def sig(z):
    z = max(min(z, 50.0), -50.0); return 1 / (1 + math.exp(-z))

def logit(p, eps=1e-4):
    p = min(max(p, eps), 1 - eps); return math.log(p / (1 - p))

def nll(a, b, x, y):
    t = 0.0
    for xi, yi in zip(x, y):
        q = min(max(sig(a * xi + b), 1e-12), 1 - 1e-12)
        t -= yi * math.log(q) + (1 - yi) * math.log(1 - q)
    return t

def fit_platt(x, y, iters=30):
    x = x[::5]; y = y[::5]
    a, b = 1.0, 0.0
    cur = nll(a, b, x, y)
    for _ in range(iters):
        ga = gb = haa = hab = hbb = 0.0
        for xi, yi in zip(x, y):
            p = sig(a * xi + b)
            w = p * (1 - p) + 1e-9
            ga += (p - yi) * xi; gb += (p - yi)
            haa += w * xi * xi; hab += w * xi; hbb += w
        det = haa * hbb - hab * hab
        da = (hbb * ga - hab * gb) / det; db = (-hab * ga + haa * gb) / det
        step = 1.0
        while step > 1e-4:
            na, nb_ = a - step * da, b - step * db
            v = nll(na, nb_, x, y)
            if v < cur:
                a, b, cur = na, nb_, v; break
            step /= 2
        else:
            break
    return a, b

