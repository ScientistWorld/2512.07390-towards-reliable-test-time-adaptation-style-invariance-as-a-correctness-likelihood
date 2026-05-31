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


def brier_score(correct, confidence):
    return float(np.mean((confidence.astype(np.float64) - correct.astype(np.float64)) ** 2))


def summarize_method(labels, pred, conf):
    correct = (pred == labels)
    return {
        "ece_percent": expected_calibration_error(correct, conf),
        "accuracy_percent": float(correct.mean() * 100.0),
    }


def evaluate_predictions(input_path):
    data = np.load(input_path, allow_pickle=True)
    labels = data["labels"]
    results = {}
    for method_name in ("mc_dropout", "sicl"):
        pred_key = f"{method_name}_pred"
        conf_key = f"{method_name}_conf"
        if pred_key in data and conf_key in data:
            results[method_name] = summarize_method(labels, data[pred_key], data[conf_key])
    metadata = data["metadata"].item() if "metadata" in data else {}
    experiment_name = metadata.get("experiment", "cifar10c_gaussian_tent")
    return experiment_name, {"results": results}


def evaluate_prediction_files(input_paths, output_path):
    scores = {"experiments": {}}
    for input_path in input_paths:
        experiment_name, experiment_scores = evaluate_predictions(input_path)
        scores["experiments"][experiment_name] = experiment_scores
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(scores, handle, indent=2)
    return scores
