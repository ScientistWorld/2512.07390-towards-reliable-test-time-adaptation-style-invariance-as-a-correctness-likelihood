"""Visible (train-slice) benchmark definition: streams, metrics, scoring.

Everything on the evaluator's side of the comparison is fixed here: which
target images arrive in which order, the batch size of the online stream, the
correctness labels and the metrics.  The fixed online adaptation and the
evaluator-owned baselines live in ``eval/train/worker.py``.  A method only
supplies a confidence estimator (``outputs/<name>/estimator.json``); see
``briefing/evaluation.md``.

This module does not import torch so the orchestrator stays light.
"""

import math
from pathlib import Path

import numpy as np

CIFAR10C_DIR = Path("data/downloads/cifar10c_visible")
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

# Visible corruptions: one or more per category, including the paper's
# hyperparameter-search corruption (Gaussian noise).  The hidden test uses the
# other eight corruption types.
VISIBLE_CORRUPTIONS = (
    "gaussian_noise", "defocus_blur", "glass_blur", "snow",
    "brightness", "elastic_transform", "jpeg_compression",
)

STREAMS = {}
for _i, _c in enumerate(VISIBLE_CORRUPTIONS):
    STREAMS[f"benign_{_c}"] = ("benign", (_c,), 1000 + _i)
STREAMS["dynamic_0"] = ("dynamic", VISIBLE_CORRUPTIONS, 2001)
STREAMS["dynamic_1"] = ("dynamic", VISIBLE_CORRUPTIONS, 2002)

EXPERIMENTS = {
    "cifar10c_benign_tent": [s for s in STREAMS if s.startswith("benign_")],
    "cifar10c_dynamic_tent": [s for s in STREAMS if s.startswith("dynamic_")],
}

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


def build_stream(stream_id):
    corr, local = stream_indices(stream_id)
    start = 0
    images = np.empty((len(local), 32, 32, 3), dtype=np.uint8)
    for ci in np.unique(corr):
        mask = corr == ci
        pool = np.load(CIFAR10C_DIR / f"{ALL_CORRUPTIONS[ci]}.npy", mmap_mode="r")
        block = np.asarray(pool[start : start + IMAGES_PER_CORRUPTION])
        images[mask] = block[local[mask]]
    labels = np.load(CIFAR10C_DIR / "labels.npy").astype(np.int64)[start : start + IMAGES_PER_CORRUPTION]
    return images, labels[local], corr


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
