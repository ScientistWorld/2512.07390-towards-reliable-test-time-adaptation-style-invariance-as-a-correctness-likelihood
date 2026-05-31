#!/bin/bash
# Visible train-slice evaluator for the anti-shortcut gym.
# Mirrors scripts/evaluate.sh's input contract: pass one or more prediction
# artifacts explicitly, or omit arguments to score every outputs/*/predictions.npz.

set -euo pipefail

cd /home/user

mkdir -p scoring

if [ "$#" -gt 0 ]; then
  INPUTS=("$@")
else
  mapfile -t INPUTS < <(find outputs -mindepth 2 -maxdepth 2 -name predictions.npz | sort)
fi

if [ "${#INPUTS[@]}" -eq 0 ]; then
  echo "No prediction artifacts found. Pass paths explicitly or create outputs/*/predictions.npz." >&2
  exit 1
fi

python -m eval.train.evaluate --input "${INPUTS[@]}" --output scoring/scores_train.json
