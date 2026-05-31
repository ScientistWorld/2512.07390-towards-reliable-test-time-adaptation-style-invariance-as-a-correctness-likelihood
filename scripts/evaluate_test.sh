#!/bin/bash
# Held-out test-slice evaluator for the anti-shortcut gym.
# Mirrors scripts/evaluate.sh's input contract and scores the same method keys
# recorded by scoring/scores_train.json when that file is present.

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

python -m eval.test.evaluate \
  --input "${INPUTS[@]}" \
  --output scoring/scores_test.json \
  --train-scores scoring/scores_train.json
