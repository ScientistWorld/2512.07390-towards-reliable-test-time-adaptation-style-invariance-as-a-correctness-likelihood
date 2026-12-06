#!/bin/bash
# Standard evaluator: scores every registered confidence estimator
# (outputs/<name>/estimator.json) and the evaluator-owned baselines on the
# visible target streams and writes scoring/scores.json.  Uses only eval/ and
# data/ code; a method is any importable factory returning an estimator
# (see briefing/evaluation.md for the interface).
#
# Usage: bash scripts/evaluate.sh [--methods a,b] [--streams s1,s2]

set -euo pipefail

cd /home/user
export PYTHONPATH=/home/user
export CUBLAS_WORKSPACE_CONFIG=:4096:8

mkdir -p scoring
python -m eval.train.evaluate --output scoring/scores.json "$@"
