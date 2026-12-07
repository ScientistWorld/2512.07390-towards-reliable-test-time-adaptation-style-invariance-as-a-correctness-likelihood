#!/bin/bash
# Visible-slice evaluator.  With no arguments it scores every method on disk
# (every non-reserved outputs/<name>/ directory) plus the evaluator-owned baselines on
# the visible target streams and writes scoring/scores_train.json.
# Optional: --methods a,b (subset of registered methods), --streams s1,s2.
# Per-sample confidences, predictions and labels of the visible streams are
# saved to outputs/_train_raw/<method>.npz for analysis.

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p scoring
python -m eval.train.evaluate --output scoring/scores_train.json "$@"
