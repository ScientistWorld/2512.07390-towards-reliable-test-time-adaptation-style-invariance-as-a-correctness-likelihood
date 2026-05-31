import json
from pathlib import Path

import numpy as np


def expected_calibration_error(correct, confidence, n_bins=15):
    correct = correct.astype(np.float64)
    confidence = confidence.astype(np.float64)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        if high == 1.0:
            mask = (confidence >= low) & (confidence <= high)
        else:
            mask = (confidence >= low) & (confidence < high)
        if not np.any(mask):
            continue
        ece += mask.mean() * abs(correct[mask].mean() - confidence[mask].mean())
    return float(ece * 100.0)


def cumulative_expected_calibration_error(correct, confidence, batch_size, n_bins=15):
    """Paper metric: average ECE over cumulative online prefixes.

    SICL reports cumulative ECE for TTA streams: after each online batch, ECE
    is computed over all predictions observed so far, then averaged over time.
    """
    if batch_size <= 0:
        raise ValueError("batch_size must be positive for cumulative ECE")
    values = []
    for end in range(batch_size, len(correct) + batch_size, batch_size):
        prefix_end = min(end, len(correct))
        values.append(
            expected_calibration_error(
                correct[:prefix_end],
                confidence[:prefix_end],
                n_bins=n_bins,
            )
        )
    return float(np.mean(values))


def brier_score(correct, confidence):
    return float(np.mean((confidence.astype(np.float64) - correct.astype(np.float64)) ** 2) * 100.0)


def balanced_accuracy(labels, pred):
    per_class = []
    for class_id in np.unique(labels):
        mask = labels == class_id
        per_class.append((pred[mask] == labels[mask]).mean())
    return float(np.mean(per_class) * 100.0)


def correctness_auroc(correct, confidence):
    correct = correct.astype(bool)
    confidence = confidence.astype(np.float64)
    positives = int(correct.sum())
    negatives = int((~correct).sum())
    if positives == len(correct):
        return 100.0
    if positives == 0 or negatives == 0:
        return 0.0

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

    positive_rank_sum = ranks[correct].sum()
    auc = (positive_rank_sum - positives * (positives + 1) / 2.0) / (positives * negatives)
    return float(auc * 100.0)


def discover_methods(data):
    methods = []
    for key in data.files:
        if not key.endswith("_pred"):
            continue
        method_name = key[: -len("_pred")]
        if f"{method_name}_conf" in data.files:
            methods.append(method_name)
    return sorted(methods)


def summarize_method(labels, pred, conf, batch_size):
    if labels.shape[0] != pred.shape[0] or labels.shape[0] != conf.shape[0]:
        raise ValueError("labels, predictions, and confidences must have matching lengths")
    if np.any(~np.isfinite(conf)) or np.any((conf < 0.0) | (conf > 1.0)):
        raise ValueError("confidence arrays must contain finite values in [0, 1]")
    correct = (pred == labels)
    return {
        "ece_percent": cumulative_expected_calibration_error(correct, conf, batch_size),
        "aggregate_ece_percent": expected_calibration_error(correct, conf),
        "accuracy_percent": float(correct.mean() * 100.0),
        "balanced_accuracy_percent": balanced_accuracy(labels, pred),
        "brier_score_percent": brier_score(correct, conf),
        "correctness_auroc_percent": correctness_auroc(correct, conf),
    }


def evaluate_predictions(input_path):
    data = np.load(input_path, allow_pickle=True)
    labels = data["labels"]
    metadata = data["metadata"].item() if "metadata" in data else {}
    batch_size = int(metadata.get("batch_size", 128))
    results = {}
    for method_name in discover_methods(data):
        results[method_name] = summarize_method(
            labels,
            data[f"{method_name}_pred"],
            data[f"{method_name}_conf"],
            batch_size,
        )
    experiment_name = metadata.get("experiment", "cifar10c_gaussian_tent")
    return experiment_name, {
        "_meta": {
            "metric": "cumulative_ece",
            "batch_size": batch_size,
            "source_artifact": str(input_path),
        },
        "results": results,
    }


def evaluate_prediction_files(input_paths, output_path):
    scores = {"experiments": {}}
    for input_path in input_paths:
        experiment_name, experiment_scores = evaluate_predictions(input_path)
        scores["experiments"][experiment_name] = experiment_scores
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(scores, handle, indent=2)
    return scores
