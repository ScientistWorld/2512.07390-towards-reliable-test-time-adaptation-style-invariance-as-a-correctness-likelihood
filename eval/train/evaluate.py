import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from eval.metrics import (
    balanced_accuracy,
    brier_score,
    correctness_auroc,
    cumulative_expected_calibration_error,
    expected_calibration_error,
)


SPLIT_SEED = 20261219
SLICE_NAME = "train"


def split_indices(num_examples):
    order = sorted(
        range(num_examples),
        key=lambda index: hashlib.blake2b(
            f"{SPLIT_SEED}:{index}".encode("ascii"), digest_size=8
        ).digest(),
    )
    midpoint = num_examples // 2
    return np.array(sorted(order[:midpoint]), dtype=np.int64)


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
    correct = pred == labels
    return {
        "ece_percent": cumulative_expected_calibration_error(correct, conf, batch_size=batch_size),
        "aggregate_ece_percent": expected_calibration_error(correct, conf),
        "accuracy_percent": float(correct.mean() * 100.0),
        "balanced_accuracy_percent": balanced_accuracy(labels, pred),
        "brier_score_percent": brier_score(correct, conf),
        "correctness_auroc_percent": correctness_auroc(correct, conf),
    }


def evaluate_predictions(input_path):
    data = np.load(input_path, allow_pickle=True)
    labels = data["labels"]
    indices = split_indices(len(labels))
    methods = discover_methods(data)
    metadata = data["metadata"].item() if "metadata" in data else {}
    batch_size = int(metadata.get("batch_size", 128))
    results = {}
    for method_name in methods:
        results[method_name] = summarize_method(
            labels[indices],
            data[f"{method_name}_pred"][indices],
            data[f"{method_name}_conf"][indices],
            batch_size,
        )
    experiment_name = metadata.get("experiment", "cifar10c_gaussian_tent")
    return experiment_name, {
        "_meta": {
            "slice": SLICE_NAME,
            "split_seed": SPLIT_SEED,
            "num_examples": int(len(indices)),
            "source_artifact": str(input_path),
        },
        "results": results,
    }


def evaluate_prediction_files(input_paths, output_path):
    scores = {
        "_meta": {"slice": SLICE_NAME, "split_seed": SPLIT_SEED},
        "experiments": {},
    }
    for input_path in input_paths:
        experiment_name, experiment_scores = evaluate_predictions(input_path)
        scores["experiments"][experiment_name] = experiment_scores
    Path(output_path).parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w") as handle:
        json.dump(scores, handle, indent=2)
    return scores


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--input",
        nargs="+",
        required=True,
        help="One or more prediction artifacts produced by a method run.",
    )
    parser.add_argument("--output", default="scoring/scores_train.json")
    args = parser.parse_args()
    scores = evaluate_prediction_files(args.input, args.output)
    print(json.dumps(scores, indent=2))


if __name__ == "__main__":
    main()
