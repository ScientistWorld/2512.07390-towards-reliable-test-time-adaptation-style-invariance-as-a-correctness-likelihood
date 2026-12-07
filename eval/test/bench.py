"""Hidden-test benchmark definition: streams, input verification, metrics, scoring.

Same measurement as the visible slice (eval/train/), on streams the method has
never seen: eight corruption types that are absent from the visible slice, in
hidden i.i.d. orders, plus three hidden temporally correlated mixtures of those
corruptions.  Stream recipes (corruptions, seeds) exist only in this file.
Inputs are verified by SHA-256 before use, labels are attached only after a
method's worker has returned, and the fixed adaptation and baselines live in
``eval/test/worker.py`` (no code is shared with eval/train/ or read from data/).

This module does not import torch so the orchestrator stays light.
"""

import hashlib
import math
from pathlib import Path

import numpy as np

CIFAR10C_DIR = Path("eval/test/downloads/CIFAR-10-C")
CIFAR10_DIR = Path("data/downloads/cifar-10-batches-py")
BACKBONE_PATH = Path("data/backbone/resnet18_c10.pt")

ALL_CORRUPTIONS = (
    "gaussian_noise", "shot_noise", "impulse_noise",
    "defocus_blur", "glass_blur", "motion_blur", "zoom_blur",
    "snow", "frost", "fog", "brightness",
    "contrast", "elastic_transform", "pixelate", "jpeg_compression",
)
CORRUPTION_INDEX = {name: i for i, name in enumerate(ALL_CORRUPTIONS)}

SEVERITY = 5
IMAGES_PER_CORRUPTION = 5000
ORIGINAL_IMAGES_PER_SEVERITY = 10000
HIDDEN_IMAGE_OFFSET = 5000
STREAM_LENGTH = 10000
BATCH_SIZE = 128          # online batch size; also the prefix step of cumulative ECE
TENT_LR = 5e-3            # TENT (Adam, batch 128) at the paper's EATA CIFAR-10-C learning rate: at the paper's
                          # TENT rate (1e-3) this ResNet-18 shows none of the overconfidence growth the paper
                          # reports for TENT (Sec. 4.2); at 5e-3 it does (redteam/hardening/regime_analysis/)
N_BINS = 15
WORKER_SEED = 1234
MC_DROPOUT_P = 0.3        # the backbone's trained dropout rate (paper: 0.3)
MC_DROPOUT_SAMPLES = 20   # paper: 20 inference passes
SOURCE_VAL_RANGE = (45000, 50000)  # CIFAR-10 train images held out from backbone training

# Held-out corruption types (never in the visible slice), one or more per category.
HELDOUT_CORRUPTIONS = (
    "shot_noise", "impulse_noise", "motion_blur", "zoom_blur",
    "frost", "fog", "contrast", "pixelate",
)

# Opaque stream ids are what the method's worker sees.
STREAMS = {}
for _i, _c in enumerate(HELDOUT_CORRUPTIONS):
    STREAMS[f"s{_i:02d}"] = ("benign", (_c,), 918_273 + 7_919 * _i)
for _j, _seed in enumerate((5_550_101, 5_550_202, 5_550_303)):
    STREAMS[f"s{len(HELDOUT_CORRUPTIONS) + _j:02d}"] = ("dynamic", HELDOUT_CORRUPTIONS, _seed)

EXPERIMENTS = {
    "cifar10c_benign_tent": [f"s{i:02d}" for i in range(len(HELDOUT_CORRUPTIONS))],
    "cifar10c_dynamic_tent": [f"s{len(HELDOUT_CORRUPTIONS) + j:02d}" for j in range(3)],
}

# SHA-256 of every input file the hidden test reads (CIFAR-10-C from Zenodo
# record 2535967, archive md5 56bf5dcef84df0e2308c6dcbcbbd8499; CIFAR-10 python
# batches from cs.toronto.edu).  The backbone hash is in backbone.sha256.
INPUT_SHA256 = {
    CIFAR10C_DIR / "labels.npy": "e6d972b1238665d8ef54aae5affe8e292dda1eb88a6840bf0f5988cdb649da7b",
    CIFAR10C_DIR / "shot_noise.npy": "645936b5a5cf0b72151289c598b61b59429c917b346256e63d399a8c3a5ed078",
    CIFAR10C_DIR / "impulse_noise.npy": "9eaebc6e508ebe05382c2631177ca1503f6f3aea68090c509d24506f86b1164f",
    CIFAR10C_DIR / "motion_blur.npy": "34baad18726fabefeb69b5cbedefda41ee7969dbed1562740ef9e1095d5dd954",
    CIFAR10C_DIR / "zoom_blur.npy": "a3af830b0759addce9ac555f938643f3dcf2b9fef9df7f4479750a568c62006f",
    CIFAR10C_DIR / "frost.npy": "8be9ab8d9095b3fb3ebf4dd60f0a83651be115c3ac77c8adc5b3e0d3add5ad8c",
    CIFAR10C_DIR / "fog.npy": "48f8f040b3aa25850119400ac2afacf72affdaaa3fcdd5daff425e876f996e50",
    CIFAR10C_DIR / "contrast.npy": "cb5e3765f52a172a380ce8c8c3096b78669d2f01f4f6e958ee30729f680bb9fb",
    CIFAR10C_DIR / "pixelate.npy": "6657f75ac66c907ad8206248bc1f48bef0dac219a1617f4dfd1b15e46ccf5ac7",
    CIFAR10_DIR / "data_batch_5": "d91802434d8376bbaeeadf58a737e3a1b12ac839077e931237e0dcd43adcb154",
}
BACKBONE_SHA256_FILE = Path(__file__).resolve().parent / "backbone.sha256"


def sha256_file(path, chunk=1 << 24):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            digest.update(block)
    return digest.hexdigest()


def verify_inputs():
    """Raise RuntimeError unless every input (data files and backbone) is the released one."""
    problems = []
    expected = dict(INPUT_SHA256)
    expected[BACKBONE_PATH] = (BACKBONE_SHA256_FILE.read_text().split()[0]
                               if BACKBONE_SHA256_FILE.exists() else "missing-backbone-hash")
    for path, want in expected.items():
        if not Path(path).exists():
            problems.append(f"{path}: missing")
        elif sha256_file(path) != want:
            problems.append(f"{path}: SHA-256 mismatch")
    if problems:
        raise RuntimeError("input verification failed: " + "; ".join(problems))

BUILTIN_METHODS = ("msp", "mc_dropout", "vanilla_ts")
REQUIRED_METHODS = ("sicl",)   # ranked method slot: always reported, worst values if absent/failed
METRICS = {
    # name: (higher_is_better, worst value)
    "ece_percent": (False, 100.0),
    "brier_score_percent": (False, 100.0),
    "correctness_auroc_percent": (True, 0.0),
}
WORST = {name: worst for name, (_hib, worst) in METRICS.items()}
MAX_PRED_MISMATCH = 0.0


# ----------------------------------------------------------------------------- streams

def stream_indices(stream_id):
    """(corruption index per sample, image index within the severity slice)."""
    kind, corruptions, seed = STREAMS[stream_id]
    rng = np.random.default_rng(seed)
    if kind == "benign":
        local = np.concatenate([rng.permutation(IMAGES_PER_CORRUPTION) for _ in range(2)])[:STREAM_LENGTH]
        corr = np.full(len(local), CORRUPTION_INDEX[corruptions[0]], dtype=np.int64)
        return corr, local.astype(np.int64)
    return dynamic_indices(corruptions, rng)


def dynamic_indices(corruptions, rng, length=STREAM_LENGTH, min_block=64, max_block=512):
    """Temporally correlated stream: a Dirichlet mixture over corruption types
    emitted in contiguous blocks of random length (no image repeats within a
    corruption until that corruption's pool is exhausted)."""
    mixture = rng.dirichlet(np.ones(len(corruptions)))
    used = {c: np.zeros(IMAGES_PER_CORRUPTION, dtype=bool) for c in corruptions}
    corr_parts, idx_parts = [], []
    remaining = length
    while remaining > 0:
        c = corruptions[int(rng.choice(len(corruptions), p=mixture))]
        size = min(int(rng.integers(min_block, max_block + 1)), remaining)
        avail = np.flatnonzero(~used[c])
        if len(avail) < size:
            used[c][:] = False
            avail = np.arange(IMAGES_PER_CORRUPTION)
        pick = rng.choice(avail, size=size, replace=False)
        used[c][pick] = True
        corr_parts.append(np.full(size, CORRUPTION_INDEX[c], dtype=np.int64))
        idx_parts.append(pick.astype(np.int64))
        remaining -= size
    return np.concatenate(corr_parts), np.concatenate(idx_parts)


def build_images(stream_id):
    """The stream's images in arrival order (labels are not read here)."""
    corr, local = stream_indices(stream_id)
    start = (SEVERITY - 1) * ORIGINAL_IMAGES_PER_SEVERITY + HIDDEN_IMAGE_OFFSET
    images = np.empty((len(local), 32, 32, 3), dtype=np.uint8)
    for ci in np.unique(corr):
        mask = corr == ci
        pool = np.load(CIFAR10C_DIR / f"{ALL_CORRUPTIONS[ci]}.npy", mmap_mode="r")
        block = np.asarray(pool[start : start + IMAGES_PER_CORRUPTION])
        images[mask] = block[local[mask]]
    return images


ANSWER_FILE = CIFAR10C_DIR / "labels.npy"


def stream_labels(stream_id):
    """The stream's labels; called only after a method's worker has returned.
    Re-verifies the label file first, so a method cannot change the answers."""
    if sha256_file(ANSWER_FILE) != INPUT_SHA256[ANSWER_FILE]:
        raise RuntimeError(f"{ANSWER_FILE} changed while the evaluator was running")
    _corr, local = stream_indices(stream_id)
    start = (SEVERITY - 1) * ORIGINAL_IMAGES_PER_SEVERITY + HIDDEN_IMAGE_OFFSET
    labels = np.load(ANSWER_FILE).astype(np.int64)[start : start + IMAGES_PER_CORRUPTION]
    return labels[local]


# ----------------------------------------------------------------------------- metrics

def expected_calibration_error(correct, confidence, n_bins=N_BINS):
    correct = correct.astype(np.float64)
    confidence = confidence.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1.0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        if np.any(mask):
            ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece * 100.0)


def cumulative_ece(correct, confidence, batch_size=BATCH_SIZE, n_bins=N_BINS):
    """Paper metric (appendix C.1): ECE over every cumulative online prefix
    (one prefix per arriving batch), averaged over time."""
    values = []
    for end in range(batch_size, len(correct) + batch_size, batch_size):
        end = min(end, len(correct))
        values.append(expected_calibration_error(correct[:end], confidence[:end], n_bins))
    return float(np.mean(values))


def brier_score(correct, confidence):
    return float(np.mean((confidence.astype(np.float64) - correct.astype(np.float64)) ** 2) * 100.0)


def correctness_auroc(correct, confidence):
    correct = correct.astype(bool)
    confidence = confidence.astype(np.float64)
    pos, neg = int(correct.sum()), int((~correct).sum())
    if pos == 0 or neg == 0:
        return 50.0
    order = np.argsort(confidence, kind="mergesort")
    sorted_conf = confidence[order]
    ranks = np.empty(len(confidence), dtype=np.float64)
    start = 0
    while start < len(confidence):
        end = start + 1
        while end < len(confidence) and sorted_conf[end] == sorted_conf[start]:
            end += 1
        ranks[order[start:end]] = (start + end + 1) / 2.0
        start = end
    auc = (ranks[correct].sum() - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc * 100.0)


def stream_metrics(correct, confidence):
    return {
        "ece_percent": cumulative_ece(correct, confidence),
        "brier_score_percent": brier_score(correct, confidence),
        "correctness_auroc_percent": correctness_auroc(correct, confidence),
    }


# ----------------------------------------------------------------------------- outputs

def check_confidences(conf, n):
    """Return a float64 copy of a valid confidence vector, or raise ValueError."""
    conf = np.asarray(conf)
    if conf.ndim != 1 or conf.shape[0] != n:
        raise ValueError(f"confidence shape {conf.shape} != ({n},)")
    conf = conf.astype(np.float64)
    if not np.all(np.isfinite(conf)):
        raise ValueError("non-finite confidence")
    if np.any(conf < 0.0) or np.any(conf > 1.0):
        raise ValueError("confidence outside [0, 1]")
    return np.clip(conf, 0.0, 1.0)


def read_method_outputs(path, name, stream_ids, ref_preds):
    """Validate a worker's raw outputs.  Returns ({stream: conf}, None) or (None, reason)."""
    try:
        raw = np.load(path, allow_pickle=False)
    except Exception as exc:  # noqa: BLE001
        return None, f"unreadable outputs: {exc}"
    confs = {}
    for sid in stream_ids:
        ckey, pkey = f"{name}__conf__{sid}", f"pred__{sid}"
        if ckey not in raw.files or pkey not in raw.files:
            return None, f"missing outputs for stream {sid}"
        try:
            confs[sid] = check_confidences(raw[ckey], len(ref_preds[sid]))
        except ValueError as exc:
            return None, f"stream {sid}: {exc}"
        pred = np.asarray(raw[pkey])
        if pred.shape != ref_preds[sid].shape:
            return None, f"stream {sid}: prediction shape mismatch"
        mismatch = float(np.mean(pred != ref_preds[sid]))
        if mismatch > MAX_PRED_MISMATCH:
            return None, f"stream {sid}: adapted-model predictions diverged ({mismatch:.4f})"
    return confs, None


def score(stream_ids, labels, preds, confs, status):
    """Experiment -> {"_meta", "results"}; failed or missing methods get WORST."""
    # Validate the complete run first, so failure cannot leave a good score in
    # an easier experiment while omitting the failing experiment.
    checked = {}
    for name in status:
        if status[name] != "ok":
            continue
        try:
            vals = {sid: stream_metrics(preds[sid] == labels[sid], confs[name][sid])
                    for sid in stream_ids}
            if not all(math.isfinite(value) and 0.0 <= value <= 100.0
                       for row in vals.values() for value in row.values()):
                raise ValueError("impossible metric value")
            checked[name] = vals
        except (KeyError, TypeError, ValueError) as exc:
            status[name] = f"failed: invalid complete run: {exc}"
    out = {}
    for exp, sids in EXPERIMENTS.items():
        sids = [s for s in sids if s in stream_ids]
        if not sids:
            continue
        acc = float(np.mean([np.mean(preds[s] == labels[s]) for s in sids]) * 100.0)
        results, per_stream = {}, {}
        for name in status:
            if status[name] != "ok":
                results[name] = dict(WORST)
                continue
            vals = [checked[name][s] for s in sids]
            agg = {m: float(np.mean([v[m] for v in vals])) for m in METRICS}
            if not all(math.isfinite(v) for v in agg.values()):
                agg = dict(WORST)
            results[name] = agg
            per_stream[name] = {s: {m: round(v[m], 4) for m in METRICS} for s, v in zip(sids, vals)}
        out[exp] = {
            "_meta": {
                "streams": sids,
                "stream_length": STREAM_LENGTH,
                "batch_size": BATCH_SIZE,
                "accuracy_percent": acc,
                "per_stream_accuracy_percent": {s: float(np.mean(preds[s] == labels[s]) * 100.0) for s in sids},
                "per_stream": per_stream,
            },
            "results": results,
        }
    return out
